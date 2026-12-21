"""T4-GPU-Benchmark für Jason Titus' Looped Qwen3.8-27B Adapter (v3.1.2) auf PrismML Ternary Bonsai 2.5 27B.

Nutzt NInfer-all (prebuilt CUDA sm_75-89 Binary) mit WaveCut/Looped-Qwen3.8-27B-Adapter-NInfer-v3
auf Ternary Bonsai 2.5 (PQ2_0 bzw. PTQ1_0 Fallback) auf einer Colab Tesla T4 (15 GB VRAM)
und testet beide Modi hintereinander auf demselben geladenen Modell:
  1) bonsai2.5-looped_t3_direct (T=3, Thinking OFF, max_tokens=512)
  2) bonsai2.5-looped_t3_think  (T=3 + LoopCD omega=0.15, Thinking-Budget=1024, max_tokens=2048)
"""

from __future__ import annotations

import argparse
import csv
import json
import os
import re
import statistics
import subprocess
import sys
import tarfile
import time
from pathlib import Path
from typing import Any

import httpx

RESULTS_DIR = Path("/tmp/ninfer_results")
ADAPTER_REPO = "WaveCut/Looped-Qwen3.8-27B-Adapter-NInfer-v3"
BASE_CANDIDATES: tuple[tuple[str, str], ...] = (
    ("pq2_0", "WaveCut/Ternary-Bonsai-2.5-27B-PQ2_0-NInfer-v3"),
    ("ptq1_0", "WaveCut/Ternary-Bonsai-2.5-27B-PTQ1_0-NInfer-v3"),
)

ARMS: tuple[dict[str, Any], ...] = (
    {
        "run_name": "bonsai2.5-looped_t3_direct",
        "max_tokens": 512,
        "disable_thinking": True,
        "extra_body": None,
    },
    {
        "run_name": "bonsai2.5-looped_t3_think",
        "max_tokens": 2048,
        "disable_thinking": False,
        "extra_body": {
            "chat_template_kwargs": {"enable_thinking": True},
            "thinking_budget": 1024,
        },
    },
)


def log(msg: str) -> None:
    print(f"[{time.strftime('%H:%M:%S')}] {msg}", flush=True)


def check_gpu() -> str:
    res = subprocess.run(["nvidia-smi"], capture_output=True, text=True, check=False)
    out = res.stdout or res.stderr
    log(f"nvidia-smi:\n{out[:900]}")
    m = re.search(r"CUDA Version:\s*([0-9]+\.[0-9]+)", out)
    return m.group(1) if m else "12.9"


def unpack_pilot_data(archive_path: Path, data_dir: Path) -> None:
    if (
        (data_dir / "cuad_ragbench" / "test.parquet").exists()
        and (data_dir / "ragbench_business" / "tatqa_test.parquet").exists()
    ):
        return
    if not archive_path.exists():
        raise FileNotFoundError(f"Pilot-Datenarchiv nicht gefunden: {archive_path}")
    data_dir.mkdir(parents=True, exist_ok=True)
    log(f"Entpacke Pilot-Daten {archive_path} -> {data_dir} ...")
    with tarfile.open(archive_path, "r:gz") as tar:
        tar.extractall(data_dir)


def select_ninfer_asset(releases: list[dict[str, Any]]) -> tuple[str, dict[str, Any]]:
    """Wählt das passende Linux-x64-CUDA-sm75/89-Build von iamwavecut/ninfer-all."""
    for rel in releases:
        assets = rel.get("assets", [])
        sm_matches = [
            a for a in assets
            if "ninfer-linux-x64-cuda" in a["name"].lower()
            and "sm70-75-80-86-89" in a["name"].lower()
            and ".tar.gz" in a["name"].lower()
        ]
        if len(sm_matches) == 1:
            return str(rel.get("tag_name")), sm_matches[0]
        if sm_matches:
            sm_matches.sort(key=lambda a: a["name"])
            return str(rel.get("tag_name")), sm_matches[0]
    raise RuntimeError("Kein passendes Linux-x64-sm75-89-Asset in iamwavecut/ninfer-all gefunden.")


def setup_ninfer_server() -> tuple[Path, dict[str, str]]:
    bin_root = Path("/tmp/ninfer_bin")
    existing = list(bin_root.rglob("ninfer-serve"))
    if existing:
        srv = existing[0]
        env = os.environ.copy()
        lib_dirs = {str(p.parent) for p in bin_root.rglob("*.so*")}
        lib_dirs.add(str(srv.parent))
        env["LD_LIBRARY_PATH"] = ":".join(sorted(lib_dirs)) + ":" + env.get("LD_LIBRARY_PATH", "")
        return srv, env

    bin_root.mkdir(parents=True, exist_ok=True)
    log("Frage neuestes iamwavecut/ninfer-all Release auf GitHub ab ...")
    resp = httpx.get(
        "https://api.github.com/repos/iamwavecut/ninfer-all/releases?per_page=8",
        headers={"Accept": "application/vnd.github+json"},
        timeout=30.0,
    )
    resp.raise_for_status()
    tag_name, asset = select_ninfer_asset(resp.json())
    tgz_path = bin_root / asset["name"]
    log(f"NInfer Release: {tag_name} -> lade {asset['name']} ({round(asset['size'] / 1e6, 1)} MB) ...")

    t0 = time.perf_counter()
    with httpx.stream("GET", asset["browser_download_url"], follow_redirects=True, timeout=300.0) as r:
        r.raise_for_status()
        with tgz_path.open("wb") as fh:
            for chunk in r.iter_bytes(chunk_size=1024 * 1024):
                fh.write(chunk)
    log(f"Download fertig in {round(time.perf_counter() - t0, 1)}s. Entpacke ...")
    with tarfile.open(tgz_path, "r:gz") as tar:
        tar.extractall(bin_root)
    tgz_path.unlink(missing_ok=True)

    servers = list(bin_root.rglob("ninfer-serve"))
    if not servers:
        raise RuntimeError("ninfer-serve Binary nach Entpacken nicht gefunden.")
    srv = servers[0]
    srv.chmod(0o755)
    env = os.environ.copy()
    lib_dirs = {str(p.parent) for p in bin_root.rglob("*.so*")}
    lib_dirs.add(str(srv.parent))
    env["LD_LIBRARY_PATH"] = ":".join(sorted(lib_dirs)) + ":" + env.get("LD_LIBRARY_PATH", "")

    ver = subprocess.run([str(srv), "--version"], env=env, capture_output=True, text=True, check=False)
    log(f"ninfer-serve --version (rc={ver.returncode}): {(ver.stdout or ver.stderr).strip()[:300]}")
    if ver.returncode != 0:
        raise RuntimeError(f"ninfer-serve Starttest fehlgeschlagen: {ver.stderr}")
    return srv, env


def download_hf_models() -> tuple[Path, list[tuple[str, Path]]]:
    """Lädt Jason Titus' NInfer-Loop-Adapter und Bonsai-2.5 Basisgewichte in /tmp/hf_cache."""
    os.environ["HF_HUB_CACHE"] = "/tmp/hf_cache"
    from huggingface_hub import hf_hub_download

    t_ad = time.perf_counter()
    log(f"Lade Loop-Adapter {ADAPTER_REPO} ...")
    adapter_path = Path(
        hf_hub_download(
            repo_id=ADAPTER_REPO,
            filename="Looped-Qwen3.8-27B-v3.1.2-adapter-ninfer-v3.ninfer",
            cache_dir="/tmp/hf_cache",
        )
    )
    log(f"Adapter bereit in {round(time.perf_counter() - t_ad, 1)}s: {adapter_path}")

    bases: list[tuple[str, Path]] = []
    # PQ2_0 zuerst laden; PTQ1_0 nur laden, falls PQ2_0 wegen VRAM scheitert
    return adapter_path, bases


def fetch_base_artifact(label: str, repo_id: str) -> Path:
    from huggingface_hub import HfApi, hf_hub_download

    api = HfApi()
    files = api.list_repo_files(repo_id=repo_id)
    ninfer_files = [f for f in files if f.endswith(".ninfer")]
    if not ninfer_files:
        raise FileNotFoundError(f"Keine .ninfer-Datei in {repo_id}")
    fname = sorted(ninfer_files)[0]
    t0 = time.perf_counter()
    log(f"[{label}] Lade {repo_id}/{fname} ...")
    path = Path(hf_hub_download(repo_id=repo_id, filename=fname, cache_dir="/tmp/hf_cache"))
    log(f"[{label}] Download fertig in {round(time.perf_counter() - t0, 1)}s ({round(path.stat().st_size / 1e9, 2)} GB)")
    return path


def start_ninfer_server(
    srv: Path,
    env: dict[str, str],
    adapter_path: Path,
    max_context: int = 12288,
) -> tuple[subprocess.Popen[bytes], float, str]:
    """Startet ninfer-serve auf T4 mit gestaffeltem VRAM-Fallback (PQ2_0+MTP -> PQ2_0 -> PTQ1_0+MTP -> PTQ1_0)."""
    last_tail = ""
    for base_label, repo_id in BASE_CANDIDATES:
        model_path = fetch_base_artifact(base_label, repo_id)
        spec_modes = (
            ("mtp3", ["--spec", "mtp", "--draft-tokens", "3"]),
            ("nomtp", ["--spec", "none"]),
        )
        for spec_label, spec_flags in spec_modes:
            variant = f"{base_label}+{spec_label}"
            log_path = Path(f"/tmp/ninfer_server_{variant}.log")
            cmd = [
                str(srv),
                str(model_path),
                "--loop-adapter", str(adapter_path),
                "--loop-passes", "3",
                "--loop-cd-omega", "auto",
                "--loop-cd-ref", "prev",
                "--model-id", "bonsai2.5-looped",
                "--host", "127.0.0.1",
                "--port", "18080",
                "--max-context", str(max_context),
                "--kv-capacity", str(max_context),
                "--max-concurrency", "1",
                "--kv-dtype", "rk8v4",
                *spec_flags,
            ]
            log(f"Starte ninfer-serve Variante '{variant}' ...")
            t0 = time.perf_counter()
            log_f = log_path.open("wb")
            proc = subprocess.Popen(cmd, env=env, stdout=log_f, stderr=subprocess.STDOUT)
            # Erste T4-Kalibrierung / CUDA-Graph-Capture kann ~2-3 Min. dauern
            deadline = time.monotonic() + 300.0
            while time.monotonic() < deadline:
                if proc.poll() is not None:
                    log_f.close()
                    txt = log_path.read_text(errors="replace")
                    last_tail = txt[-1200:]
                    log(f"Variante '{variant}' beendet (rc={proc.returncode}): {txt[-300:]}")
                    break
                try:
                    r = httpx.get("http://127.0.0.1:18080/v1/models", timeout=2.0)
                    if r.status_code == 200:
                        startup_s = round(time.perf_counter() - t0, 2)
                        return proc, startup_s, variant
                except Exception:
                    pass
                time.sleep(2.0)
            else:
                proc.kill()
                proc.wait()
                log_f.close()
                last_tail = log_path.read_text(errors="replace")[-1200:]

    raise RuntimeError(f"Alle NInfer T4-Varianten fehlgeschlagen:\n{last_tail}")


def warmup_and_probe() -> None:
    for arm_name, payload in (
        (
            "direct",
            {
                "model": "bonsai2.5-looped",
                "messages": [{"role": "user", "content": "Say OK."}],
                "max_tokens": 8,
                "temperature": 0.0,
                "chat_template_kwargs": {"enable_thinking": False},
            },
        ),
        (
            "think",
            {
                "model": "bonsai2.5-looped",
                "messages": [{"role": "user", "content": "What is 17+25? Answer briefly."}],
                "max_tokens": 128,
                "temperature": 0.0,
                "chat_template_kwargs": {"enable_thinking": True},
                "thinking_budget": 64,
            },
        ),
    ):
        r = httpx.post("http://127.0.0.1:18080/v1/chat/completions", json=payload, timeout=120.0)
        log(f"Warmup-{arm_name} HTTP {r.status_code}: {r.text[:240]}")
        r.raise_for_status()


def rewrite_model_tag(jsonl_path: Path, model_tag: str) -> None:
    if not jsonl_path.exists():
        return
    lines = []
    for raw in jsonl_path.read_text(encoding="utf-8").splitlines():
        if not raw.strip():
            continue
        rec = json.loads(raw)
        rec["model"] = model_tag
        lines.append(json.dumps(rec, ensure_ascii=False))
    jsonl_path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def build_arms(
    direct_max_tokens: int,
    think_max_tokens: int,
    thinking_budget: int,
) -> tuple[dict[str, Any], ...]:
    return (
        {
            "run_name": "bonsai2.5-looped_t3_direct",
            "max_tokens": direct_max_tokens,
            "disable_thinking": True,
            "extra_body": None,
        },
        {
            "run_name": "bonsai2.5-looped_t3_think",
            "max_tokens": think_max_tokens,
            "disable_thinking": False,
            "extra_body": {
                "chat_template_kwargs": {"enable_thinking": True},
                "thinking_budget": thinking_budget,
            },
        },
    )


def summarize_results(results_dir: Path, run_meta: dict[str, Any], arms: tuple[dict[str, Any], ...] = ARMS) -> None:
    rows: list[dict[str, Any]] = []
    for arm in arms:
        key = arm["run_name"]
        jsonl_path = results_dir / f"{key}.jsonl"
        meta = run_meta.get(key, {})
        records: list[dict[str, Any]] = []
        if jsonl_path.exists():
            for line in jsonl_path.read_text(encoding="utf-8").splitlines():
                if line.strip():
                    try:
                        records.append(json.loads(line))
                    except json.JSONDecodeError:
                        pass
        ok_recs = [r for r in records if not r.get("error")]
        err_recs = [r for r in records if r.get("error")]
        ttfts = sorted(r["ttft_ms"] for r in ok_recs if r.get("ttft_ms") is not None)
        totals = sorted(r["total_latency_ms"] for r in ok_recs if r.get("total_latency_ms") is not None)
        speeds = sorted(r["decode_tokens_per_sec"] for r in ok_recs if r.get("decode_tokens_per_sec") is not None)
        vrams = [r["peak_vram_mb"] for r in ok_recs if r.get("peak_vram_mb") is not None]
        non_empty = sum(1 for r in ok_recs if (r.get("response_text") or "").strip())
        avg_reason_chars = (
            round(statistics.mean(len(r.get("reasoning_text") or "") for r in ok_recs), 1)
            if ok_recs
            else None
        )
        p95_ttft = ttfts[min(len(ttfts) - 1, int(0.95 * len(ttfts)))] if ttfts else None
        pct_1s = round(100.0 * sum(1 for x in ttfts if x <= 1000.0) / len(ttfts), 1) if ttfts else None
        pct_10s = round(100.0 * sum(1 for x in totals if x <= 10000.0) / len(totals), 1) if totals else None
        rows.append({
            "model": key,
            "variant": meta.get("variant"),
            "status": meta.get("status", "ok" if ok_recs else "missing"),
            "ok_count": len(ok_recs),
            "non_empty_count": non_empty,
            "error_count": len(err_recs),
            "median_ttft_ms": round(statistics.median(ttfts), 1) if ttfts else None,
            "p95_ttft_ms": round(p95_ttft, 1) if p95_ttft is not None else None,
            "median_total_ms": round(statistics.median(totals), 1) if totals else None,
            "median_tok_per_s": round(statistics.median(speeds), 2) if speeds else None,
            "max_vram_mb": max(vrams) if vrams else None,
            "avg_reasoning_chars": avg_reason_chars,
            "pct_under_1s_ttft": pct_1s,
            "pct_under_10s_total": pct_10s,
            "server_startup_s": meta.get("server_startup_s"),
            "error": meta.get("error"),
        })

    (results_dir / "pilot_t4_looped_bonsai_summary.json").write_text(
        json.dumps(rows, indent=2, ensure_ascii=False), encoding="utf-8"
    )
    with (results_dir / "pilot_t4_looped_bonsai_summary.csv").open("w", newline="", encoding="utf-8") as fh:
        w = csv.DictWriter(fh, fieldnames=list(rows[0].keys()))
        w.writeheader()
        w.writerows(rows)
    log(f"Summary geschrieben: {results_dir / 'pilot_t4_looped_bonsai_summary.json'}")


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--dry-run", action="store_true")
    parser.add_argument("--n-per-task", type=int, default=5)
    parser.add_argument("--tasks", type=str, default="cuad,qmsum,finqa,germandpr,avemio_hard")
    parser.add_argument("--direct-max-tokens", type=int, default=512)
    parser.add_argument("--think-max-tokens", type=int, default=2048)
    parser.add_argument("--thinking-budget", type=int, default=1024)
    parser.add_argument("--max-context", type=int, default=12288)
    parser.add_argument("--results-dir", type=Path, default=RESULTS_DIR)
    parser.add_argument("--data-archive", type=Path, default=Path("/tmp/pilot_data_pack.tar.gz"))
    parser.add_argument("--items-file", type=Path, default=None)
    args = parser.parse_args([] if (len(sys.argv) >= 3 and sys.argv[1] == "-f") else None)

    arms = build_arms(args.direct_max_tokens, args.think_max_tokens, args.thinking_budget)
    tasks = [t.strip() for t in args.tasks.split(",") if t.strip()]

    if args.dry_run:
        print(json.dumps({
            "adapter": ADAPTER_REPO,
            "base_candidates": [r for _, r in BASE_CANDIDATES],
            "arms": [a["run_name"] for a in arms],
            "tasks": tasks,
            "n_per_task": args.n_per_task,
            "direct_max_tokens": args.direct_max_tokens,
            "think_max_tokens": args.think_max_tokens,
            "thinking_budget": args.thinking_budget,
            "max_context": args.max_context,
            "results_dir": str(args.results_dir),
        }, indent=2))
        return

    args.results_dir.mkdir(parents=True, exist_ok=True)
    for resume_name in ("bonsai2.5-looped_t3_direct.jsonl", "bonsai2.5-looped_t3_think.jsonl"):
        staged = Path("/tmp") / f"resume_{resume_name}"
        target = args.results_dir / resume_name
        if staged.exists() and (not target.exists() or staged.stat().st_size > target.stat().st_size):
            shutil_src = staged.read_text(encoding="utf-8")
            target.write_text(shutil_src, encoding="utf-8")
            log(f"Resume-Checkpoint übernommen: {target} ({target.stat().st_size} B)")
    done_flag = Path("/tmp/NINFER_DONE")
    fail_flag = Path("/tmp/NINFER_FAILED")
    done_flag.unlink(missing_ok=True)
    fail_flag.unlink(missing_ok=True)

    proc: subprocess.Popen[bytes] | None = None
    run_meta: dict[str, Any] = {}
    try:
        check_gpu()
        if args.items_file is None or not args.items_file.exists():
            unpack_pilot_data(args.data_archive, Path("/tmp/pilot_data"))
        srv, env = setup_ninfer_server()
        adapter_path, _ = download_hf_models()
        proc, startup_s, variant = start_ninfer_server(srv, env, adapter_path, max_context=args.max_context)
        log(f"NInfer-Serve bereit in {startup_s}s ({variant})! Prüfe Warmup Direct+Think ...")
        warmup_and_probe()

        for arm in arms:
            run_name = arm["run_name"]
            bench_cmd = [
                sys.executable, "/tmp/run_benchmark.py",
                "--backend", "local",
                "--model", "bonsai2.5-looped",
                "--base-url", "http://127.0.0.1:18080/v1",
                "--data-dir", "/tmp/pilot_data",
                "--out-dir", str(args.results_dir),
                "--run-name", run_name,
                "--tasks", ",".join(tasks),
                "--n-per-task", str(args.n_per_task),
                "--seed", "42",
                "--max-tokens", str(arm["max_tokens"]),
                "--max-context-chars", "14000",
                "--temperature", "0.0",
            ]
            if args.items_file is not None and args.items_file.exists():
                bench_cmd.extend(["--items-file", str(args.items_file)])
            if arm["disable_thinking"]:
                bench_cmd.append("--disable-thinking")
            if arm["extra_body"] is not None:
                bench_cmd.extend(["--extra-body-json", json.dumps(arm["extra_body"])])

            log(f"=== Starte Arm: {run_name} ===")
            res = subprocess.run(bench_cmd, check=False)
            rewrite_model_tag(args.results_dir / f"{run_name}.jsonl", run_name)
            run_meta[run_name] = {
                "variant": variant,
                "status": "ok" if res.returncode == 0 else f"bench_rc_{res.returncode}",
                "server_startup_s": startup_s,
            }
            summarize_results(args.results_dir, run_meta, arms=arms)

        done_flag.write_text("ok\n", encoding="utf-8")
        log("=== PILOT_T4_LOOPED_BONSAI_DONE ===")
    except Exception as exc:
        log(f"FATAL: {exc}")
        fail_flag.write_text(f"{type(exc).__name__}: {exc}\n", encoding="utf-8")
        raise
    finally:
        if proc is not None:
            proc.terminate()
            try:
                proc.wait(timeout=15)
            except subprocess.TimeoutExpired:
                proc.kill()
                proc.wait()


if __name__ == "__main__":
    main()
