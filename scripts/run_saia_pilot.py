"""Führt die GWDG SAIA Cloud-Baseline (3 große Referenzmodelle) lokal über HTTPS
auf exakt denselben 25 Pilot-Aufgaben aus und schreibt Summary + JSONLs nach results/pilot_saia/.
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

SAIA_MODELS: tuple[str, ...] = (
    "qwen3.5-397b-a17b",
    "mistral-large-4-1t-a52b",
    "gemma-4-31b-it",
)


def summarize(out_dir: Path) -> None:
    rows: list[dict[str, Any]] = []
    for model in SAIA_MODELS:
        jsonl_path = out_dir / f"{model}.jsonl"
        recs: list[dict[str, Any]] = []
        if jsonl_path.exists():
            for line in jsonl_path.read_text(encoding="utf-8").splitlines():
                if line.strip():
                    recs.append(json.loads(line))
        ok_recs = [r for r in recs if not r.get("error")]
        err_recs = [r for r in recs if r.get("error")]
        ttfts = sorted(r["ttft_ms"] for r in ok_recs if r.get("ttft_ms") is not None)
        totals = sorted(r["total_latency_ms"] for r in ok_recs if r.get("total_latency_ms") is not None)
        speeds = sorted(r["decode_tokens_per_sec"] for r in ok_recs if r.get("decode_tokens_per_sec") is not None)
        p95_ttft = ttfts[min(len(ttfts) - 1, int(0.95 * len(ttfts)))] if ttfts else None
        rows.append({
            "model": model,
            "ok_count": len(ok_recs),
            "error_count": len(err_recs),
            "median_ttft_ms": round(statistics.median(ttfts), 1) if ttfts else None,
            "p95_ttft_ms": round(p95_ttft, 1) if p95_ttft is not None else None,
            "median_total_ms": round(statistics.median(totals), 1) if totals else None,
            "median_tok_per_s": round(statistics.median(speeds), 2) if speeds else None,
            "max_vram_mb": None,
        })
    (out_dir / "pilot_saia_summary.json").write_text(
        json.dumps(rows, indent=2, ensure_ascii=False), encoding="utf-8"
    )
    with (out_dir / "pilot_saia_summary.csv").open("w", newline="", encoding="utf-8") as fh:
        w = csv.DictWriter(fh, fieldnames=list(rows[0].keys()))
        w.writeheader()
        w.writerows(rows)
    print(f"SAIA Summary geschrieben: {out_dir / 'pilot_saia_summary.json'}", flush=True)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--data-dir",
        type=Path,
        default=Path("/Users/leostrietzel/Projekte/Grafiken/Uni/Forschungsmethoden/projekt/benchmark/data/pilot_local"),
    )
    parser.add_argument(
        "--out-dir",
        type=Path,
        default=Path("/Users/leostrietzel/Projekte/Grafiken/Uni/Forschungsmethoden/projekt/benchmark/results/pilot_saia"),
    )
    parser.add_argument("--n-per-task", type=int, default=5)
    parser.add_argument("--dry-run", action="store_true")
    args = parser.parse_args()

    if args.dry_run:
        print(json.dumps({
            "models": list(SAIA_MODELS),
            "data_dir": str(args.data_dir),
            "out_dir": str(args.out_dir),
            "n_per_task": args.n_per_task,
        }, indent=2))
        return

    env_path = Path(__file__).resolve().parents[1] / ".env"
    load_dotenv(env_path)
    base_url = os.getenv("SAIA_BASE_URL", "https://chat-ai.academiccloud.de/v1")
    args.out_dir.mkdir(parents=True, exist_ok=True)
    bench_script = Path(__file__).resolve().parent / "run_benchmark.py"

    for model in SAIA_MODELS:
        print(f"\n=== SAIA Cloud-Baseline: {model} ===", flush=True)
        cmd = [
            sys.executable, str(bench_script),
            "--backend", "saia",
            "--model", model,
            "--base-url", base_url,
            "--data-dir", str(args.data_dir),
            "--out-dir", str(args.out_dir),
            "--run-name", model,
            "--n-per-task", str(args.n_per_task),
            "--seed", "42",
            "--max-tokens", "512",
            "--max-context-chars", "14000",
            "--temperature", "0.0",
        ]
        if "mistral" not in model.lower():
            cmd.append("--disable-thinking")
        subprocess.run(cmd, check=False)
        summarize(args.out_dir)

    print("=== PILOT_SAIA_DONE ===", flush=True)


if __name__ == "__main__":
    main()
