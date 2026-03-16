#!/usr/bin/env python3
"""
Shard-and-resume pipeline for scaling MEDIQ fixed-continuation experiments.

What it does
------------
1. Loads a source JSONL benchmark.
2. Deterministically shuffles and selects a user-specified number of samples.
3. Splits them into shard JSONLs.
4. Runs mediq_four_action_fixed_continuation_v3.py on each shard.
5. Merges shard artifacts into one combined artifacts.jsonl / audit_cases.jsonl.
6. Optionally runs the offline router evaluators on the merged artifacts.

This is meant for the stage where the fixed-continuation branch scaffold is working,
but learning on only ~40 unique cases is too noisy. The right next move is to scale
artifact generation to something like 120-200 unique cases with the *same* observed-only
protocol, then rerun the downstream offline analyses.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
from pathlib import Path
import random
import shlex
import subprocess
import sys
from typing import Any, Dict, Iterable, List, Optional, Sequence


def normalize_space(text: Any) -> str:
    if text is None:
        return ""
    return " ".join(str(text).split())


DEFAULT_BASE_SCRIPT = "/mnt/data/mediq_four_action_fixed_continuation_v3.py"
DEFAULT_ROUTER_SCRIPT = "/mnt/data/mediq_cost_sensitive_router_offline_v1.py"
DEFAULT_NEIGHBOR_SCRIPT = "/mnt/data/mediq_local_neighbor_router_v1.py"


def load_jsonl(path: Path) -> List[Dict[str, Any]]:
    items: List[Dict[str, Any]] = []
    with path.open("r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            items.append(json.loads(line))
    return items


def write_jsonl(items: Iterable[Dict[str, Any]], path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as f:
        for item in items:
            f.write(json.dumps(item, ensure_ascii=False) + "\n")


def chunked(items: Sequence[Dict[str, Any]], size: int) -> List[List[Dict[str, Any]]]:
    return [list(items[i:i + size]) for i in range(0, len(items), size)]


def stable_sample_key(sample: Dict[str, Any]) -> str:
    """
    Best-effort stable key for manifesting source examples.
    Prefers explicit IDs when available; otherwise hashes visible fields.
    """
    for k in [
        "id",
        "question_id",
        "qid",
        "case_id",
        "uuid",
        "uid",
        "example_id",
    ]:
        v = sample.get(k)
        if normalize_space(v):
            return f"{k}:{normalize_space(v)}"

    stem = {
        "question": normalize_space(sample.get("question")),
        "options": sample.get("options"),
        "answer": normalize_space(sample.get("answer") or sample.get("label") or sample.get("correct_answer")),
        "context": sample.get("context"),
    }
    blob = json.dumps(stem, ensure_ascii=False, sort_keys=True)
    digest = hashlib.sha1(blob.encode("utf-8")).hexdigest()[:16]
    return f"sha1:{digest}"


def unique_by_key(items: Sequence[Dict[str, Any]]) -> List[Dict[str, Any]]:
    seen = set()
    out: List[Dict[str, Any]] = []
    for item in items:
        key = stable_sample_key(item)
        if key in seen:
            continue
        seen.add(key)
        out.append(item)
    return out


def run_subprocess(cmd: List[str], cwd: Optional[Path] = None) -> None:
    printable = " ".join(shlex.quote(x) for x in cmd)
    print(f"\n[RUN] {printable}\n", flush=True)
    subprocess.run(cmd, check=True, cwd=str(cwd) if cwd else None)


def merge_jsonl_files(paths: Sequence[Path], out_path: Path) -> int:
    out_path.parent.mkdir(parents=True, exist_ok=True)
    count = 0
    with out_path.open("w", encoding="utf-8") as out:
        for path in paths:
            if not path.exists():
                continue
            with path.open("r", encoding="utf-8") as f:
                for line in f:
                    if not line.strip():
                        continue
                    out.write(line.rstrip("\n") + "\n")
                    count += 1
    return count


def parse_bool_flag(value: bool) -> List[str]:
    return [""] if value else []


def build_base_command(args: argparse.Namespace, shard_path: Path, shard_outdir: Path) -> List[str]:
    cmd = [
        args.python_executable,
        args.base_script,
        "--data", str(shard_path),
        "--model", args.model,
        "--limit", str(args._current_shard_size),
        "--initial_k", str(args.initial_k),
        "--clarify_costs", args.clarify_costs,
        "--retrieve_costs", args.retrieve_costs,
        "--wrong_penalty", str(args.wrong_penalty),
        "--abstain_utility", str(args.abstain_utility),
        "--tie_break", args.tie_break,
        "--channel_source", args.channel_source,
        "--split_scope", args.split_scope,
        "--ambiguous_to", args.ambiguous_to,
        "--selector_method", args.selector_method,
        "--selector_top_m", str(args.selector_top_m),
        "--oracle_candidate_budget", str(args.oracle_candidate_budget),
        "--outdir", str(shard_outdir),
        "--sleep", str(args.sleep),
    ]

    if args.split_model:
        cmd.extend(["--split_model", args.split_model])
    if args.selector_model:
        cmd.extend(["--selector_model", args.selector_model])
    if args.disable_branch_fallback:
        cmd.append("--disable_branch_fallback")
    if args.skip_oracles:
        cmd.append("--skip_oracles")
    if args.no_cache:
        cmd.append("--no_cache")
    elif args.cache_path:
        cmd.extend(["--cache_path", args.cache_path])

    return cmd


def build_offline_command(
    python_executable: str,
    script_path: Path,
    artifacts_path: Path,
    outdir: Path,
    args: argparse.Namespace,
    *,
    disable_text_features: bool = False,
) -> List[str]:
    cmd = [
        python_executable,
        str(script_path),
        "--artifacts", str(artifacts_path),
        "--outdir", str(outdir),
        "--clarify_costs", args.clarify_costs,
        "--retrieve_costs", args.retrieve_costs,
        "--wrong_penalty", str(args.wrong_penalty),
        "--abstain_utility", str(args.abstain_utility),
        "--tie_break", args.tie_break,
        "--max_text_features", str(args.max_text_features),
    ]
    if script_path.name == Path(DEFAULT_ROUTER_SCRIPT).name:
        cmd.extend(["--n_splits", str(args.group_cv_splits), "--seed", str(args.seed)])
    else:
        cmd.extend([
            "--n_splits", str(args.group_cv_splits),
            "--inner_splits", str(args.inner_splits),
            "--k_grid", args.k_grid,
            "--beta_grid", args.beta_grid,
            "--tau_grid", args.tau_grid,
        ])
    if disable_text_features:
        cmd.append("--disable_text_features")
    return cmd


def main() -> None:
    parser = argparse.ArgumentParser(description="Scale MEDIQ fixed-continuation runs via sharding and optional offline evaluation.")
    parser.add_argument("--data", type=str, required=True, help="Source benchmark JSONL")
    parser.add_argument("--outdir", type=str, default="results_mediq_scale_pipeline_v1")
    parser.add_argument("--python_executable", type=str, default=sys.executable)
    parser.add_argument("--base_script", type=str, default=DEFAULT_BASE_SCRIPT)
    parser.add_argument("--router_script", type=str, default=DEFAULT_ROUTER_SCRIPT)
    parser.add_argument("--neighbor_script", type=str, default=DEFAULT_NEIGHBOR_SCRIPT)

    parser.add_argument("--total_limit", type=int, default=160, help="Number of unique source cases to include after shuffling")
    parser.add_argument("--shard_size", type=int, default=20, help="Cases per shard run")
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--resume", action="store_true", help="Skip shard runs that already have summary.json")
    parser.add_argument("--run_offline", action="store_true", help="Run offline router evaluators on merged artifacts")
    parser.add_argument("--run_no_text_ablations", action="store_true", help="Also rerun offline evaluators with text features disabled")

    # Base branch-continuation args (mirrors v3 script)
    parser.add_argument("--model", type=str, default="gpt-4o-mini")
    parser.add_argument("--split_model", type=str, default=None)
    parser.add_argument("--selector_model", type=str, default=None)
    parser.add_argument("--initial_k", type=int, default=1)
    parser.add_argument("--clarify_costs", type=str, default="0.05,0.10")
    parser.add_argument("--retrieve_costs", type=str, default="0.05,0.10")
    parser.add_argument("--wrong_penalty", type=float, default=2.0)
    parser.add_argument("--abstain_utility", type=float, default=-0.10)
    parser.add_argument("--tie_break", type=str, default="answer,abstain,clarify,retrieve")
    parser.add_argument("--channel_source", type=str, default="auto", choices=["auto", "annotated_only", "llm"])
    parser.add_argument("--split_scope", type=str, default="observed_only", choices=["observed_only", "full_context"])
    parser.add_argument("--ambiguous_to", type=str, default="retrieve", choices=["retrieve", "clarify", "both", "ignore"])
    parser.add_argument("--selector_method", type=str, default="llm", choices=["llm", "lexical"])
    parser.add_argument("--selector_top_m", type=int, default=4)
    parser.add_argument("--oracle_candidate_budget", type=int, default=3)
    parser.add_argument("--disable_branch_fallback", action="store_true")
    parser.add_argument("--skip_oracles", action="store_true")
    parser.add_argument("--sleep", type=float, default=0.0)
    parser.add_argument("--cache_path", type=str, default=None, help="Shared cache path passed to all shard runs")
    parser.add_argument("--no_cache", action="store_true")

    # Offline-eval args
    parser.add_argument("--group_cv_splits", type=int, default=5)
    parser.add_argument("--inner_splits", type=int, default=4)
    parser.add_argument("--max_text_features", type=int, default=1000)
    parser.add_argument("--k_grid", type=str, default="5,9,13")
    parser.add_argument("--beta_grid", type=str, default="0.0,0.5,1.0")
    parser.add_argument("--tau_grid", type=str, default="0,2,5")

    args = parser.parse_args()

    data_path = Path(args.data)
    if not data_path.exists():
        raise FileNotFoundError(f"Data file not found: {data_path}")
    base_script = Path(args.base_script)
    if not base_script.exists():
        raise FileNotFoundError(f"Base script not found: {base_script}")

    outdir = Path(args.outdir)
    outdir.mkdir(parents=True, exist_ok=True)
    shards_data_dir = outdir / "shards_data"
    shard_runs_dir = outdir / "shard_runs"
    merged_dir = outdir / "merged"
    offline_dir = outdir / "offline"
    manifest_path = outdir / "pipeline_manifest.json"

    if args.cache_path is None and not args.no_cache:
        args.cache_path = str(outdir / "shared_api_cache.sqlite")

    samples = unique_by_key(load_jsonl(data_path))
    rng = random.Random(args.seed)
    rng.shuffle(samples)

    if args.total_limit <= 0:
        raise ValueError("--total_limit must be positive")
    selected = samples[: min(args.total_limit, len(samples))]
    if not selected:
        raise ValueError("No samples selected from source JSONL")

    shards = chunked(selected, args.shard_size)

    shard_manifests: List[Dict[str, Any]] = []
    artifact_paths: List[Path] = []
    audit_paths: List[Path] = []
    shard_summary_paths: List[Path] = []

    for shard_idx, shard in enumerate(shards):
        shard_name = f"shard_{shard_idx:03d}"
        shard_data_path = shards_data_dir / f"{shard_name}.jsonl"
        shard_outdir = shard_runs_dir / shard_name
        shard_summary = shard_outdir / "summary.json"
        shard_artifacts = shard_outdir / "artifacts.jsonl"
        shard_audit = shard_outdir / "audit_cases.jsonl"

        write_jsonl(shard, shard_data_path)

        shard_manifest = {
            "shard": shard_name,
            "n_samples": len(shard),
            "data_path": str(shard_data_path),
            "outdir": str(shard_outdir),
            "sample_keys": [stable_sample_key(x) for x in shard],
        }
        shard_manifests.append(shard_manifest)

        should_run = True
        if args.resume and shard_summary.exists() and shard_artifacts.exists():
            should_run = False
            print(f"[SKIP] {shard_name} already completed: {shard_outdir}", flush=True)

        if should_run:
            args._current_shard_size = len(shard)
            cmd = build_base_command(args, shard_data_path, shard_outdir)
            run_subprocess(cmd)

        if not shard_artifacts.exists():
            raise FileNotFoundError(f"Expected shard artifacts not found: {shard_artifacts}")
        artifact_paths.append(shard_artifacts)
        if shard_audit.exists():
            audit_paths.append(shard_audit)
        if shard_summary.exists():
            shard_summary_paths.append(shard_summary)

    merged_artifacts_path = merged_dir / "artifacts.jsonl"
    merged_audit_path = merged_dir / "audit_cases.jsonl"
    merged_artifact_rows = merge_jsonl_files(artifact_paths, merged_artifacts_path)
    merged_audit_rows = merge_jsonl_files(audit_paths, merged_audit_path)

    top_manifest: Dict[str, Any] = {
        "source_data": str(data_path),
        "python_executable": args.python_executable,
        "base_script": str(base_script),
        "router_script": str(Path(args.router_script)),
        "neighbor_script": str(Path(args.neighbor_script)),
        "seed": args.seed,
        "requested_total_limit": args.total_limit,
        "selected_unique_cases": len(selected),
        "shard_size": args.shard_size,
        "n_shards": len(shards),
        "shared_cache_path": None if args.no_cache else args.cache_path,
        "merged_artifacts_path": str(merged_artifacts_path),
        "merged_artifact_rows": merged_artifact_rows,
        "merged_audit_path": str(merged_audit_path),
        "merged_audit_rows": merged_audit_rows,
        "shards": shard_manifests,
    }

    offline_outputs: Dict[str, str] = {}
    if args.run_offline:
        router_script = Path(args.router_script)
        neighbor_script = Path(args.neighbor_script)
        if not router_script.exists():
            raise FileNotFoundError(f"Router script not found: {router_script}")
        if not neighbor_script.exists():
            raise FileNotFoundError(f"Neighbor script not found: {neighbor_script}")

        router_outdir = offline_dir / "cost_sensitive_router"
        neighbor_outdir = offline_dir / "local_neighbor_router"
        run_subprocess(build_offline_command(args.python_executable, router_script, merged_artifacts_path, router_outdir, args))
        run_subprocess(build_offline_command(args.python_executable, neighbor_script, merged_artifacts_path, neighbor_outdir, args))
        offline_outputs["router_summary"] = str(router_outdir / "summary.json")
        offline_outputs["router_compact"] = str(router_outdir / "compact_policy_summaries.json")
        offline_outputs["neighbor_summary"] = str(neighbor_outdir / "summary.json")
        offline_outputs["neighbor_compact"] = str(neighbor_outdir / "compact_policy_summaries.json")

        if args.run_no_text_ablations:
            router_outdir_nt = offline_dir / "cost_sensitive_router_no_text"
            neighbor_outdir_nt = offline_dir / "local_neighbor_router_no_text"
            run_subprocess(build_offline_command(args.python_executable, router_script, merged_artifacts_path, router_outdir_nt, args, disable_text_features=True))
            run_subprocess(build_offline_command(args.python_executable, neighbor_script, merged_artifacts_path, neighbor_outdir_nt, args, disable_text_features=True))
            offline_outputs["router_summary_no_text"] = str(router_outdir_nt / "summary.json")
            offline_outputs["router_compact_no_text"] = str(router_outdir_nt / "compact_policy_summaries.json")
            offline_outputs["neighbor_summary_no_text"] = str(neighbor_outdir_nt / "summary.json")
            offline_outputs["neighbor_compact_no_text"] = str(neighbor_outdir_nt / "compact_policy_summaries.json")

    top_manifest["offline_outputs"] = offline_outputs

    with manifest_path.open("w", encoding="utf-8") as f:
        json.dump(top_manifest, f, indent=2, ensure_ascii=False)

    print(json.dumps({
        "saved": {
            "pipeline_manifest": str(manifest_path),
            "merged_artifacts": str(merged_artifacts_path),
            "merged_audit": str(merged_audit_path),
            **offline_outputs,
        },
        "metadata": {
            "selected_unique_cases": len(selected),
            "n_shards": len(shards),
            "merged_artifact_rows": merged_artifact_rows,
            "merged_audit_rows": merged_audit_rows,
        }
    }, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
