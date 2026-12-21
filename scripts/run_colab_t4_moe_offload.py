"""T4-High-RAM MoE-Offloading-Pilot (15 GB VRAM + 51 GB System-RAM) auf Google Colab.

Testet die 3 größeren MoE-/Hybrid-Modelle (gemma4-26b-a4b_q4, granite4-h-small_q4,
inkling2-mini_q4) mittels llama.cpp MoE-RAM-Offloading (--n-cpu-moe / --cpu-moe)
auf einer Tesla T4 High-RAM und vergleicht Peak-VRAM, TTFT, Tokens/s gegen L4-Voll-VRAM.
"""

from __future__ import annotations

import argparse
import csv
import json
import os
import re
import shutil
import statistics
import subprocess
import sys
import tarfile
import time
from pathlib import Path
from typing import Any

import httpx

DRIVE_MODELS_DIR = Path("/content/drive/MyDrive/forschungsmethoden_models")
DRIVE_DATA_DIR = Path("/content/drive/MyDrive/forschungsmethoden_datasets")
DRIVE_RESULTS_DIR = Path("/content/drive/MyDrive/forschungsmethoden_results/pilot_l4_moe")

PILOT_DATA_FILES: tuple[tuple[str, str], ...] = (
    ("cuad_ragbench/test.parquet", "cuad_ragbench/test.parquet"),
    ("qmsum/test.parquet", "qmsum/test.parquet"),
    ("ragbench_business/finqa_test.parquet", "ragbench_business/finqa_test.parquet"),
    ("germandpr/test.parquet", "germandpr/test.parquet"),
    ("avemio_german_rag_hard/all.parquet", "avemio_german_rag_hard/all.parquet"),
)

# (key, partial_n_cpu_moe, max_tokens)
# gemma4-26b-a4b (~17 GB): ~12-15 Layer-Experten ins RAM -> ~11-12 GB VRAM
# granite4-h-small (~19.5 GB): ~20 Layer-Experten ins RAM -> ~11-13 GB VRAM
# inkling2-mini (~18.7 GB): ~12 Layer-Experten ins RAM + max_tokens=2048 gegen Thinking-Abbruch
MOE_MODELS: tuple[tuple[str, int, int], ...] = (
    ("gemma4-26b-a4b_q4", 12, 512),
    ("granite4-h-small_q4", 20, 512),
    ("inkling2-mini_q4", 12, 2048),
)


def log(msg: str) -> None:
    print(f"[{time.strftime('%H:%M:%S')}] {msg}", flush=True)


def check_gpu() -> str:
    res = subprocess.run(["nvidia-smi"], capture_output=True, text=True, check=False)
    out = res.stdout or res.stderr
    log(f"nvidia-smi:\n{out[:900]}")
    m = re.search(r"CUDA Version:\s*([0-9]+\.[0-9]+)", out)
    return m.group(1) if m else "12.8"


def _parse_cuda_tuple(cuda_ver: str) -> tuple[int, int]:
    m = re.search(r"(\d+)\.(\d+)", cuda_ver)
    return (int(m.group(1)), int(m.group(2))) if m else (12, 8)


def select_llama_cuda_assets(
    releases: list[dict[str, Any]],
    cuda_ver: str,
) -> tuple[str, dict[str, Any], dict[str, Any] | None]:
    drv_ver = _parse_cuda_tuple(cuda_ver)
    for release in releases:
        assets = release.get("assets", [])
        candidates: list[tuple[tuple[int, int], dict[str, Any]]] = []
        for a in assets:
            name = a["name"].lower()
            if (
                name.startswith("llama-")
                and "ubuntu" in name
                and "x64" in name
                and "cuda-" in name
                and "cudart" not in name
                and name.endswith(".tar.gz")
            ):
                m = re.search(r"cuda-(\d+)\.(\d+)", name)
                if m:
                    candidates.append(((int(m.group(1)), int(m.group(2))), a))
        if not candidates:
            continue
        compatible = [c for c in candidates if c[0] <= drv_ver]
        chosen_ver, main_asset = (
            max(compatible, key=lambda c: c[0]) if compatible else min(candidates, key=lambda c: c[0])
        )
        cuda_tag = f"cuda-{chosen_ver[0]}.{chosen_ver[1]}"
        cudart_asset = next(
            (
                a
                for a in assets
                if a["name"].lower().startswith("cudart")
                and "ubuntu" in a["name"].lower()
                and "x64" in a["name"].lower()
                and cuda_tag in a["name"].lower()
                and a["name"].lower().endswith(".tar.gz")
            ),
            None,
        )
        return str(release.get("tag_name")), main_asset, cudart_asset
    raise RuntimeError("Kein ggml-org/llama.cpp Release mit Ubuntu-x64-CUDA-Binary gefunden.")


def setup_llama_server(cuda_ver: str) -> tuple[Path, dict[str, str]]:
    bin_root = Path("/tmp/llama_bin")
    existing = list(bin_root.rglob("llama-server"))
    if existing:
        srv = existing[0]
        env = os.environ.copy()
        lib_dirs = {str(p.parent) for p in bin_root.rglob("*.so*")}
        lib_dirs.add(str(srv.parent))
        env["LD_LIBRARY_PATH"] = ":".join(sorted(lib_dirs)) + ":" + env.get("LD_LIBRARY_PATH", "")
        return srv, env

    bin_root.mkdir(parents=True, exist_ok=True)
    log("Frage neueste ggml-org/llama.cpp Releases auf GitHub ab ...")
    resp = httpx.get(
        "https://api.github.com/repos/ggml-org/llama.cpp/releases?per_page=15",
        headers={"Accept": "application/vnd.github+json"},
        timeout=30.0,
    )
    resp.raise_for_status()
    tag_name, main_asset, cudart_asset = select_llama_cuda_assets(resp.json(), cuda_ver)
    to_download = [main_asset] + ([cudart_asset] if cudart_asset else [])
    log(f"llama.cpp Release: {tag_name} -> Assets: {[a['name'] for a in to_download]}")

    for asset in to_download:
        tgz_path = bin_root / asset["name"]
        log(f"Lade {asset['name']} ({round(asset['size'] / 1e6, 1)} MB) ...")
        with httpx.stream("GET", asset["browser_download_url"], follow_redirects=True, timeout=180.0) as r:
            r.raise_for_status()
            with tgz_path.open("wb") as fh:
                for chunk in r.iter_bytes(chunk_size=1024 * 1024):
                    fh.write(chunk)
        with tarfile.open(tgz_path, "r:gz") as tar:
            tar.extractall(bin_root)
        tgz_path.unlink(missing_ok=True)

    srv = next(bin_root.rglob("llama-server"))
    srv.chmod(0o755)
    env = os.environ.copy()
    lib_dirs = {str(p.parent) for p in bin_root.rglob("*.so*")}
    lib_dirs.add(str(srv.parent))
    env["LD_LIBRARY_PATH"] = ":".join(sorted(lib_dirs)) + ":" + env.get("LD_LIBRARY_PATH", "")

    devs = subprocess.run([str(srv), "--list-devices"], env=env, capture_output=True, text=True, check=False)
    devs_out = ((devs.stdout or "") + "\n" + (devs.stderr or "")).strip()
    log(f"llama-server --list-devices (rc={devs.returncode}):\n{devs_out[:500]}")
    if devs.returncode != 0 or "cuda" not in devs_out.lower():
        raise RuntimeError(f"Kein CUDA-Device in llama-server gefunden:\n{devs_out}")

    hlp = subprocess.run([str(srv), "--help"], env=env, capture_output=True, text=True, check=False)
    moe_lines = [ln for ln in (hlp.stdout + "\n" + hlp.stderr).splitlines() if "moe" in ln.lower()]
    log("Unterstützte MoE-Flags:\n" + "\n".join(moe_lines[:12]))
    return srv, env


def stage_pilot_data(data_dir: Path, tmp_data_dir: Path) -> None:
    tmp_data_dir.mkdir(parents=True, exist_ok=True)
    for src_rel, dst_rel in PILOT_DATA_FILES:
        src = data_dir / src_rel
        dst = tmp_data_dir / dst_rel
        if dst.exists() and dst.stat().st_size == src.stat().st_size:
            continue
        dst.parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(src, dst)


def find_gguf_in_drive(key: str) -> Path:
    model_dir = DRIVE_MODELS_DIR / key
    ggufs = sorted(
        p for p in model_dir.rglob("*.gguf")
        if p.stat().st_size > 100_000_000 and "mmproj" not in p.name.lower()
    )
    if not ggufs:
        raise FileNotFoundError(f"Keine GGUF für {key} in {model_dir}")
    return ggufs[0]


def count_ok_rows(jsonl_path: Path) -> int:
    if not jsonl_path.exists():
        return 0
    ok = 0
    for line in jsonl_path.read_text(encoding="utf-8").splitlines():
        if line.strip():
            try:
                rec = json.loads(line)
                if rec.get("task_id") and not rec.get("error"):
                    ok += 1
            except json.JSONDecodeError:
                pass
    return ok


def start_llama_server_moe(
    srv: Path,
    env: dict[str, str],
    model_path: Path,
    log_path: Path,
    n_cpu_moe: int,
) -> tuple[subprocess.Popen[bytes], float, str]:
    """Startet llama-server mit MoE-Offloading: zuerst --n-cpu-moe N, bei VRAM-OOM Fallback auf --cpu-moe."""
    base_cmd = [
        str(srv),
        "-m", str(model_path),
        "--host", "127.0.0.1",
        "--port", "18080",
        "-ngl", "99",
        "-c", "8192",
        "-fa", "on",
        "--jinja",
        "--reasoning-budget", "0",
        "--reasoning-format", "auto",
    ]
    variants: list[tuple[str, list[str]]] = [
        (f"n-cpu-moe={n_cpu_moe}", base_cmd + ["--n-cpu-moe", str(n_cpu_moe)]),
        ("cpu-moe", base_cmd + ["--cpu-moe"]),
        ("ot-exps-cpu", base_cmd + ["-ot", ".ffn_.*_exps.=CPU"]),
    ]

    last_tail = ""
    for label, cmd in variants:
        log(f"Starte llama-server Variante '{label}' ...")
        t0 = time.perf_counter()
        log_f = log_path.open("wb")
        proc = subprocess.Popen(cmd, env=env, stdout=log_f, stderr=subprocess.STDOUT)
        deadline = time.monotonic() + 180.0
        while time.monotonic() < deadline:
            if proc.poll() is not None:
                log_f.close()
                txt = log_path.read_text(errors="replace")
                last_tail = txt[-1000:]
                log(f"Variante '{label}' beendet (rc={proc.returncode}), prüfe nächste Variante ...")
                break
            try:
                r = httpx.get("http://127.0.0.1:18080/health", timeout=2.0)
                if r.status_code == 200:
                    startup_s = round(time.perf_counter() - t0, 2)
                    return proc, startup_s, label
            except Exception:
                pass
            time.sleep(1.5)
        else:
            proc.kill()
            proc.wait()
            log_f.close()
            last_tail = log_path.read_text(errors="replace")[-1000:]
    raise RuntimeError(f"Alle MoE-Offload-Varianten fehlgeschlagen:\n{last_tail}")


def warmup_server(model_key: str) -> None:
    try:
        httpx.post(
            "http://127.0.0.1:18080/v1/chat/completions",
            json={
                "model": model_key,
                "messages": [{"role": "user", "content": "Say OK."}],
                "max_tokens": 8,
                "temperature": 0.0,
            },
            timeout=90.0,
        )
    except Exception as exc:
        log(f"Warmup-Hinweis ({model_key}): {exc}")


def summarize_results(results_dir: Path, run_meta: dict[str, Any]) -> None:
    summary_rows: list[dict[str, Any]] = []
    for key, _, max_tok in MOE_MODELS:
        run_key = f"{key}_l4moe"
        jsonl_path = results_dir / f"{run_key}.jsonl"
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

        p95_ttft = ttfts[min(len(ttfts) - 1, int(0.95 * len(ttfts)))] if ttfts else None
        pct_1s = round(100.0 * sum(1 for x in ttfts if x <= 1000.0) / len(ttfts), 1) if ttfts else None
        pct_10s = round(100.0 * sum(1 for x in totals if x <= 10000.0) / len(totals), 1) if totals else None

        summary_rows.append({
            "model": run_key,
            "offload_mode": meta.get("offload_mode"),
            "max_tokens": max_tok,
            "status": meta.get("status", "ok" if ok_recs else "missing"),
            "ok_count": len(ok_recs),
            "error_count": len(err_recs),
            "median_ttft_ms": round(statistics.median(ttfts), 1) if ttfts else None,
            "p95_ttft_ms": round(p95_ttft, 1) if p95_ttft is not None else None,
            "median_total_ms": round(statistics.median(totals), 1) if totals else None,
            "median_tok_per_s": round(statistics.median(speeds), 2) if speeds else None,
            "max_vram_mb": max(vrams) if vrams else None,
            "pct_under_1s_ttft": pct_1s,
            "pct_under_10s_total": pct_10s,
            "server_startup_s": meta.get("server_startup_s"),
            "error": meta.get("error"),
        })

    (results_dir / "pilot_l4_moe_summary.json").write_text(
        json.dumps(summary_rows, indent=2, ensure_ascii=False), encoding="utf-8"
    )
    with (results_dir / "pilot_l4_moe_summary.csv").open("w", newline="", encoding="utf-8") as fh:
        writer = csv.DictWriter(fh, fieldnames=list(summary_rows[0].keys()))
        writer.writeheader()
        writer.writerows(summary_rows)
    log(f"Summary geschrieben nach {results_dir / 'pilot_l4_moe_summary.json'}")


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--dry-run", action="store_true")
    parser.add_argument("--n-per-task", type=int, default=5)
    if len(sys.argv) >= 3 and sys.argv[1] == "-f" and sys.argv[2].endswith(".json"):
        args = parser.parse_args([])
    else:
        args = parser.parse_args()

    if args.dry_run:
        print(json.dumps({
            "models": [{"key": k, "n_cpu_moe": n, "max_tokens": mt} for k, n, mt in MOE_MODELS],
            "n_per_task": args.n_per_task,
            "drive_results_dir": str(DRIVE_RESULTS_DIR),
        }, indent=2))
        return

    cuda_ver = check_gpu()
    srv, env = setup_llama_server(cuda_ver)
    tmp_data = Path("/tmp/pilot_data")
    stage_pilot_data(DRIVE_DATA_DIR, tmp_data)
    DRIVE_RESULTS_DIR.mkdir(parents=True, exist_ok=True)

    run_meta: dict[str, Any] = {}
    for key, n_cpu_moe, max_tok in MOE_MODELS:
        run_key = f"{key}_l4moe"
        out_jsonl = DRIVE_RESULTS_DIR / f"{run_key}.jsonl"
        target_total = args.n_per_task * 5
        if count_ok_rows(out_jsonl) >= target_total:
            log(f"[{run_key}] Bereits {target_total} fehlerfreie Aufgaben vorhanden -> überspringe.")
            run_meta[key] = {"status": "skipped_existing"}
            continue

        tmp_gguf = Path("/tmp/current_model.gguf")
        proc = None
        try:
            src_gguf = find_gguf_in_drive(key)
            t_cp = time.perf_counter()
            log(f"[{run_key}] Kopiere {src_gguf.name} ({round(src_gguf.stat().st_size / 1e9, 2)} GB) -> /tmp ...")
            shutil.copyfile(src_gguf, tmp_gguf)
            log(f"[{run_key}] Kopie fertig in {round(time.perf_counter() - t_cp, 1)}s.")

            srv_log = Path(f"/tmp/llama_server_{run_key}.log")
            proc, startup_s, mode = start_llama_server_moe(srv, env, tmp_gguf, srv_log, n_cpu_moe)
            log(f"[{run_key}] Server bereit in {startup_s}s (mode={mode}). Sende Warmup ...")
            warmup_server(run_key)

            bench_cmd = [
                sys.executable, "/tmp/run_benchmark.py",
                "--backend", "local",
                "--model", run_key,
                "--base-url", "http://127.0.0.1:18080/v1",
                "--data-dir", str(tmp_data),
                "--out-dir", str(DRIVE_RESULTS_DIR),
                "--run-name", run_key,
                "--n-per-task", str(args.n_per_task),
                "--seed", "42",
                "--max-tokens", str(max_tok),
                "--max-context-chars", "14000",
                "--temperature", "0.0",
                "--disable-thinking",
            ]
            res = subprocess.run(bench_cmd, check=False)
            run_meta[key] = {
                "offload_mode": mode,
                "status": "ok" if res.returncode == 0 else f"bench_rc_{res.returncode}",
                "server_startup_s": startup_s,
            }
        except Exception as exc:
            log(f"[{run_key}] FEHLER: {exc}")
            run_meta[key] = {"status": "error", "error": str(exc)}
        finally:
            if proc is not None:
                proc.terminate()
                try:
                    proc.wait(timeout=15)
                except subprocess.TimeoutExpired:
                    proc.kill()
                    proc.wait()
            tmp_gguf.unlink(missing_ok=True)
            summarize_results(DRIVE_RESULTS_DIR, run_meta)

    summarize_results(DRIVE_RESULTS_DIR, run_meta)
    log("=== PILOT_T4_MOE_DONE ===")


if __name__ == "__main__":
    main()
