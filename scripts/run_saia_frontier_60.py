"""Führt Frontier-Baselines über GWDG SAIA auf dem exakten n=60-Setup (T4-Vergleichsset)
inkl. optionaler reasoning_effort-Stufen (z. B. model@effort), Rate-Limit-Schutz,
Checkpointing und deepseek-v4.1-flash-1017-Evaluation aus.
"""

from __future__ import annotations

import argparse
import csv
import json
import os
import statistics
import subprocess
import sys
from pathlib import Path
from typing import Any

from dotenv import load_dotenv

DEFAULT_SPECS: tuple[str, ...] = (
    "glm-5.3-flash",
    "glm-5.3-flash@low",
)
TASKS = "cuad,qmsum,finqa,tatqa,germandpr,avemio_hard"


def parse_spec(spec: str) -> tuple[str, str, str]:
    """Wandelt 'glm-5.3-flash@low' in (model, effort, run_name) um."""
    if "@" in spec:
        model, effort = spec.split("@", 1)
        model, effort = model.strip(), effort.strip()
        return model, effort, f"{model}_effort_{effort}"
    model = spec.strip()
    return model, "", model


def summarize(out_dir: Path, run_names: list[str]) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    ordered = list(dict.fromkeys(run_names + [
        p.stem for p in sorted(out_dir.glob("*.jsonl")) if not p.name.startswith("judge_")
    ]))
    for run_name in ordered:
        jsonl_path = out_dir / f"{run_name}.jsonl"
        if not jsonl_path.exists():
            continue
        by_task: dict[str, dict[str, Any]] = {}
        for line in jsonl_path.read_text(encoding="utf-8").splitlines():
            if not line.strip():
                continue
            rec = json.loads(line)
            tid = rec.get("task_id", "")
            prev = by_task.get(tid)
            if prev is None or (prev.get("error") and not rec.get("error")):
                by_task[tid] = rec
        recs = list(by_task.values())
        ok_recs = [r for r in recs if not r.get("error")]
        err_recs = [r for r in recs if r.get("error")]
        ttfts = sorted(r["ttft_ms"] for r in ok_recs if r.get("ttft_ms") is not None)
        ttfas = sorted(r["ttfa_ms"] for r in ok_recs if r.get("ttfa_ms") is not None)
        totals = sorted(r["total_latency_ms"] for r in ok_recs if r.get("total_latency_ms") is not None)
        speeds = sorted(r["decode_tokens_per_sec"] for r in ok_recs if r.get("decode_tokens_per_sec") is not None)
        rtoks = [r["reasoning_tokens"] for r in ok_recs if r.get("reasoning_tokens") is not None]
        trunc_n = sum(1 for r in ok_recs if r.get("finish_reason") == "length")
        rows.append({
            "model": run_name,
            "ok_count": len(ok_recs),
            "error_count": len(err_recs),
            "truncated_count": trunc_n,
            "median_ttft_ms": round(statistics.median(ttfts), 1) if ttfts else None,
            "median_ttfa_ms": round(statistics.median(ttfas), 1) if ttfas else None,
            "median_total_ms": round(statistics.median(totals), 1) if totals else None,
            "median_tok_per_s": round(statistics.median(speeds), 2) if speeds else None,
            "avg_reasoning_tokens": round(statistics.mean(rtoks), 1) if rtoks else None,
        })
    if rows:
        (out_dir / "frontier_saia_summary.json").write_text(
            json.dumps(rows, indent=2, ensure_ascii=False), encoding="utf-8"
        )
        with (out_dir / "frontier_saia_summary.csv").open("w", newline="", encoding="utf-8") as fh:
            w = csv.DictWriter(fh, fieldnames=list(rows[0].keys()))
            w.writeheader()
            w.writerows(rows)
    return rows


def main() -> None:
    bench_root = Path(__file__).resolve().parents[1]
    parser = argparse.ArgumentParser()
    parser.add_argument("--models", nargs="+", default=list(DEFAULT_SPECS), help="z.B. glm-5.3-flash glm-5.3-flash@low")
    parser.add_argument("--data-dir", type=Path, default=bench_root / "data/pilot_local")
    parser.add_argument("--out-dir", type=Path, default=bench_root / "results/frontier_saia_60")
    parser.add_argument("--env-file", type=Path, default=bench_root / ".env")
    parser.add_argument("--n-per-task", type=int, default=10)
    parser.add_argument("--max-tokens", type=int, default=4096)
    parser.add_argument("--max-context-chars", type=int, default=14000)
    parser.add_argument("--request-delay", type=float, default=1.5)
    parser.add_argument("--max-retries", type=int, default=6)
    parser.add_argument("--judge-workers", type=int, default=2)
    parser.add_argument("--judge-delay", type=float, default=1.2)
    parser.add_argument("--judge-model", type=str, default="deepseek-v4.1-flash-1017")
    parser.add_argument("--skip-judge", action="store_true")
    parser.add_argument("--dry-run", action="store_true")
    args = parser.parse_args()

    parsed = [parse_spec(s) for s in args.models]
    run_names = [p[2] for p in parsed]

    if args.dry_run:
        print(json.dumps({
            "specs": [{"model": m, "reasoning_effort": e or "(default)", "run_name": rn} for m, e, rn in parsed],
            "tasks": TASKS.split(","),
            "n_per_task": args.n_per_task,
            "expected_model_requests": len(parsed) * 6 * args.n_per_task,
            "expected_judge_requests": 0 if args.skip_judge else len(parsed) * 6 * args.n_per_task,
            "request_delay_s": args.request_delay,
            "max_retries": args.max_retries,
            "judge_workers": args.judge_workers,
            "judge_delay_s": args.judge_delay,
            "out_dir": str(args.out_dir),
        }, indent=2, ensure_ascii=False))
        return

    load_dotenv(args.env_file, override=False)
    base_url = os.getenv("SAIA_BASE_URL", "https://chat-ai.academiccloud.de/v1")
    args.out_dir.mkdir(parents=True, exist_ok=True)
    bench_script = Path(__file__).resolve().parent / "run_benchmark.py"
    judge_script = Path(__file__).resolve().parent / "judge_pilot_saia.py"

    aborted = False
    for model, effort, run_name in parsed:
        effort_lbl = effort or "default"
        print(f"\n=== SAIA Frontier Baseline (n={6 * args.n_per_task}): {run_name} (effort={effort_lbl}) ===", flush=True)
        cmd = [
            sys.executable, str(bench_script),
            "--backend", "saia",
            "--model", model,
            "--base-url", base_url,
            "--env-file", str(args.env_file),
            "--data-dir", str(args.data_dir),
            "--out-dir", str(args.out_dir),
            "--run-name", run_name,
            "--tasks", TASKS,
            "--n-per-task", str(args.n_per_task),
            "--seed", "42",
            "--max-tokens", str(args.max_tokens),
            "--max-context-chars", str(args.max_context_chars),
            "--temperature", "0.0",
            "--request-delay", str(args.request_delay),
            "--max-retries", str(args.max_retries),
            "--max-consecutive-errors", "3",
        ]
        if effort:
            cmd.extend(["--reasoning-effort", effort])
        res = subprocess.run(cmd, check=False)
        summarize(args.out_dir, run_names)
        if res.returncode != 0:
            print(f"WARNUNG: {run_name} beendet mit Exit-Code {res.returncode}. Checkpoint gespeichert.", flush=True)
            aborted = True
            break

    if not args.skip_judge:
        print(f"\n=== SAIA Judge ({args.judge_model}) ===", flush=True)
        jcmd = [
            sys.executable, str(judge_script),
            "--results-dir", str(args.out_dir),
            "--judge-model", args.judge_model,
            "--workers", str(args.judge_workers),
            "--max-retries", str(args.max_retries),
            "--request-delay", str(args.judge_delay),
        ]
        jres = subprocess.run(jcmd, check=False)
        if jres.returncode != 0:
            aborted = True

    if aborted:
        raise SystemExit(2)
    print("\n=== FRONTIER_SAIA_60_DONE ===", flush=True)


if __name__ == "__main__":
    main()
