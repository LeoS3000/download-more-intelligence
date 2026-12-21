"""Orchestriert den T4-GPU-Pilot-Lauf (5 Tasks x 5 Aufgaben = 25 Aufgaben/Modell)
auf Google Colab für alle T4-fähigen GGUF-Modelle in Google Drive.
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
DRIVE_RESULTS_DIR = Path("/content/drive/MyDrive/forschungsmethoden_results/pilot_t4")

PILOT_DATA_FILES: tuple[tuple[str, str], ...] = (
    ("cuad_ragbench/test.parquet", "cuad_ragbench/test.parquet"),
    ("qmsum/test.parquet", "qmsum/test.parquet"),
    ("ragbench_business/finqa_test.parquet", "ragbench_business/finqa_test.parquet"),
    ("germandpr/test.parquet", "germandpr/test.parquet"),
    ("avemio_german_rag_hard/all.parquet", "avemio_german_rag_hard/all.parquet"),
)

T4_MODELS: tuple[tuple[str, str], ...] = (
    ("qwen3.5-4b_q4", "qwen3.5-4b_q4/Qwen3.5-4B-Q4_K_M.gguf"),
    ("gemma4-e4b_q4", "gemma4-e4b_q4/gemma-4-E4B-it-Q4_K_M.gguf"),
    ("qwen3.5-9b_q4", "qwen3.5-9b_q4/Qwen3.5-9B-Q4_K_M.gguf"),
    ("qwen3.5-9b_q8", "qwen3.5-9b_q8/Qwen3.5-9B-Q8_0.gguf"),
    ("gemma4-12b_q4", "gemma4-12b_q4/gemma-4-12b-it-Q4_K_M.gguf"),
    ("phi4-14b_q4", "phi4-14b_q4/phi-4-Q4_K_M.gguf"),
    ("bonsai2.5-27b_q2", "bonsai2.5-27b_q2/Ternary-Bonsai-2.5-27B-Q2_0.gguf"),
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
    """Wählt das neueste ggml-org/llama.cpp Release mit kompatiblem Ubuntu-x64-CUDA-Asset."""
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
        if compatible:
            chosen_ver, main_asset = max(compatible, key=lambda c: c[0])
        else:
            chosen_ver, main_asset = min(candidates, key=lambda c: c[0])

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
    """Lädt das offizielle Linux-x64-CUDA-Binary von ggml-org/llama.cpp."""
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
    releases = resp.json()
    tag_name, main_asset, cudart_asset = select_llama_cuda_assets(releases, cuda_ver)
    to_download = [main_asset] + ([cudart_asset] if cudart_asset else [])
    log(
        f"llama.cpp Release: {tag_name} -> Assets: "
        f"{[a['name'] for a in to_download]} (Driver CUDA {cuda_ver})"
    )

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

    servers = list(bin_root.rglob("llama-server"))
    if not servers:
        raise RuntimeError("llama-server Binary nach Entpacken nicht gefunden.")
    srv = servers[0]
    srv.chmod(0o755)
    env = os.environ.copy()
    lib_dirs = {str(p.parent) for p in bin_root.rglob("*.so*")}
    lib_dirs.add(str(srv.parent))
    env["LD_LIBRARY_PATH"] = ":".join(sorted(lib_dirs)) + ":" + env.get("LD_LIBRARY_PATH", "")

    ver = subprocess.run([str(srv), "--version"], env=env, capture_output=True, text=True, check=False)
    log(f"llama-server --version (rc={ver.returncode}): {(ver.stdout or ver.stderr).strip()[:300]}")
    if ver.returncode != 0:
        raise RuntimeError(f"llama-server Starttest fehlgeschlagen: {ver.stderr}")

    devs = subprocess.run([str(srv), "--list-devices"], env=env, capture_output=True, text=True, check=False)
    devs_out = ((devs.stdout or "") + "\n" + (devs.stderr or "")).strip()
    log(f"llama-server --list-devices (rc={devs.returncode}):\n{devs_out[:500]}")
    if devs.returncode != 0 or "cuda" not in devs_out.lower():
        raise RuntimeError(f"Kein CUDA-Device in llama-server gefunden:\n{devs_out}")
    return srv, env


def stage_pilot_data(data_dir: Path, tmp_data_dir: Path) -> None:
    tmp_data_dir.mkdir(parents=True, exist_ok=True)
    for src_rel, dst_rel in PILOT_DATA_FILES:
        src = data_dir / src_rel
        dst = tmp_data_dir / dst_rel
        if dst.exists() and dst.stat().st_size == src.stat().st_size:
            continue
        dst.parent.mkdir(parents=True, exist_ok=True)
        log(f"Kopiere Pilot-Dataset {src_rel} nach {dst} ...")
        shutil.copyfile(src, dst)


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


def start_llama_server(
    srv: Path,
    env: dict[str, str],
    model_path: Path,
    log_path: Path,
) -> tuple[subprocess.Popen[bytes], float]:
    """Startet llama-server mit Fallback ohne --reasoning-budget falls älterer Build."""
    base_cmd = [
        str(srv),
        "-m", str(model_path),
        "--host", "127.0.0.1",
        "--port", "18080",
        "-ngl", "99",
        "-c", "8192",
        "-fa", "on",
        "--jinja",
    ]
    variants = [
        base_cmd + ["--reasoning-budget", "0", "--reasoning-format", "auto"],
        base_cmd,
    ]
    for cmd in variants:
        t0 = time.perf_counter()
        log_f = log_path.open("wb")
        proc = subprocess.Popen(cmd, env=env, stdout=log_f, stderr=subprocess.STDOUT)
        deadline = time.monotonic() + 150.0
        while time.monotonic() < deadline:
            if proc.poll() is not None:
                log_f.close()
                txt = log_path.read_text(errors="replace")
                if "unknown argument" in txt.lower() or "invalid argument" in txt.lower():
                    log("Server lehnte Reasoning-Flags ab, nutze Fallback ohne Flags ...")
                    break
                raise RuntimeError(f"llama-server beendet (rc={proc.returncode}):\n{txt[-1200:]}")
            try:
                r = httpx.get("http://127.0.0.1:18080/health", timeout=2.0)
                if r.status_code == 200:
                    startup_s = round(time.perf_counter() - t0, 2)
                    return proc, startup_s
            except Exception:
                pass
            time.sleep(1.5)
        else:
            proc.kill()
            proc.wait()
            log_f.close()
            raise TimeoutError(f"llama-server Healthcheck-Timeout:\n{log_path.read_text(errors='replace')[-1200:]}")
    raise RuntimeError("llama-server konnte nicht gestartet werden.")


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
            timeout=60.0,
        )
    except Exception as exc:
        log(f"Warmup-Hinweis ({model_key}): {exc}")


def summarize_results(results_dir: Path, run_meta: dict[str, Any]) -> None:
    summary_rows: list[dict[str, Any]] = []
    for key, _ in T4_MODELS:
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

        p95_ttft = ttfts[min(len(ttfts) - 1, int(0.95 * len(ttfts)))] if ttfts else None
        pct_1s = round(100.0 * sum(1 for x in ttfts if x <= 1000.0) / len(ttfts), 1) if ttfts else None
        pct_10s = round(100.0 * sum(1 for x in totals if x <= 10000.0) / len(totals), 1) if totals else None

        summary_rows.append({
            "model": key,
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

    (results_dir / "pilot_t4_summary.json").write_text(
        json.dumps(summary_rows, indent=2, ensure_ascii=False), encoding="utf-8"
    )
    with (results_dir / "pilot_t4_summary.csv").open("w", newline="", encoding="utf-8") as fh:
        writer = csv.DictWriter(fh, fieldnames=list(summary_rows[0].keys()))
        writer.writeheader()
        writer.writerows(summary_rows)
    log(f"Summary geschrieben nach {results_dir / 'pilot_t4_summary.json'}")


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--dry-run", action="store_true")
    parser.add_argument("--n-per-task", type=int, default=5)
    parser.add_argument("--only", type=str, default="")
    if len(sys.argv) >= 3 and sys.argv[1] == "-f" and sys.argv[2].endswith(".json"):
        args = parser.parse_args([])
    else:
        args = parser.parse_args()

    only_filter = {x.strip() for x in args.only.split(",") if x.strip()}
    selected_models = [m for m in T4_MODELS if not only_filter or m[0] in only_filter]

    if args.dry_run:
        print(json.dumps({
            "models": [m[0] for m in selected_models],
            "n_per_task": args.n_per_task,
            "items_per_model": args.n_per_task * 5,
            "drive_results_dir": str(DRIVE_RESULTS_DIR),
        }, indent=2))
        return

    cuda_ver = check_gpu()
    srv, env = setup_llama_server(cuda_ver)
    tmp_data = Path("/tmp/pilot_data")
    stage_pilot_data(DRIVE_DATA_DIR, tmp_data)
    DRIVE_RESULTS_DIR.mkdir(parents=True, exist_ok=True)

    run_meta: dict[str, Any] = {}
    for key, rel_gguf in selected_models:
        out_jsonl = DRIVE_RESULTS_DIR / f"{key}.jsonl"
        target_total = args.n_per_task * 5
        if count_ok_rows(out_jsonl) >= target_total:
            log(f"[{key}] Bereits {target_total} fehlerfreie Aufgaben vorhanden -> überspringe.")
            run_meta[key] = {"status": "skipped_existing"}
            continue

        src_gguf = DRIVE_MODELS_DIR / rel_gguf
        if not src_gguf.exists():
            log(f"[{key}] FEHLT auf Drive: {src_gguf}")
            run_meta[key] = {"status": "missing_gguf", "error": f"Nicht gefunden: {src_gguf}"}
            continue

        tmp_gguf = Path("/tmp/current_model.gguf")
        proc = None
        try:
            t_cp = time.perf_counter()
            log(f"[{key}] Kopiere {src_gguf.name} ({round(src_gguf.stat().st_size / 1e9, 2)} GB) nach /tmp ...")
            shutil.copyfile(src_gguf, tmp_gguf)
            log(f"[{key}] Kopie fertig in {round(time.perf_counter() - t_cp, 1)}s. Starte llama-server ...")

            srv_log = Path(f"/tmp/llama_server_{key}.log")
            proc, startup_s = start_llama_server(srv, env, tmp_gguf, srv_log)
            log(f"[{key}] Server bereit in {startup_s}s. Sende Warmup ...")
            warmup_server(key)

            bench_cmd = [
                sys.executable, "/tmp/run_benchmark.py",
                "--backend", "local",
                "--model", key,
                "--base-url", "http://127.0.0.1:18080/v1",
                "--data-dir", str(tmp_data),
                "--out-dir", str(DRIVE_RESULTS_DIR),
                "--run-name", key,
                "--n-per-task", str(args.n_per_task),
                "--seed", "42",
                "--max-tokens", "512",
                "--max-context-chars", "14000",
                "--temperature", "0.0",
                "--disable-thinking",
            ]
            res = subprocess.run(bench_cmd, check=False)
            run_meta[key] = {
                "status": "ok" if res.returncode == 0 else f"bench_rc_{res.returncode}",
                "server_startup_s": startup_s,
            }
        except Exception as exc:
            log(f"[{key}] FEHLER: {exc}")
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
    log("=== PILOT_T4_DONE ===")


if __name__ == "__main__":
    main()
