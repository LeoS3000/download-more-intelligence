"""Orchestriert die High-Token-Budget Thinking-vs-Non-Thinking-Studie auf Colab T4.

Vergleicht auf Tesla T4 (15 GB VRAM) für alle kompatiblen Modelle:
  - Direct (Non-Thinking): max_tokens=2048, --reasoning-budget 0, enable_thinking=False
  - Thinking (High Budget): max_tokens=4096, --reasoning-budget 2560, enable_thinking=True

Lädt GGUFs direkt über Hugging Face nach /tmp (kein Google-Drive-FUSE),
bereinigt Modellgewichte direkt nach jedem Modell und speichert jede Aufgabe
sofort als Checkpoint-JSONL.
"""

from __future__ import annotations

import argparse
import csv
import fnmatch
import json
import os
import re
import shutil
import statistics
import subprocess
import sys
import tarfile
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import httpx


@dataclass(frozen=True)
class T4ModelSpec:
    """Konfiguration eines T4-Modells für Direct- vs. Thinking-Vergleiche."""

    key: str
    repos: tuple[str, ...]
    patterns: tuple[str, ...]
    thinking_mode: str  # "enable_thinking" | "reasoning_effort" | "direct_only"
    n_cpu_moe: int | None = None
    requires_high_ram: bool = False
    ctx_size: int = 12288


T4_STUDY_MODELS: tuple[T4ModelSpec, ...] = (
    T4ModelSpec(
        key="qwen3.5-4b_q4",
        repos=("unsloth/Qwen3.5-4B-GGUF",),
        patterns=("*Q4_K_M*.gguf",),
        thinking_mode="enable_thinking",
    ),
    T4ModelSpec(
        key="gemma4-e4b_q4",
        repos=("unsloth/gemma-4-E4B-it-GGUF", "ggml-org/gemma-4-E4B-it-GGUF"),
        patterns=("*Q4_K_M*.gguf",),
        thinking_mode="enable_thinking",
    ),
    T4ModelSpec(
        key="qwen3.5-9b_q4",
        repos=("unsloth/Qwen3.5-9B-GGUF",),
        patterns=("*Q4_K_M*.gguf",),
        thinking_mode="enable_thinking",
    ),
    T4ModelSpec(
        key="gemma4-12b_q4",
        repos=("unsloth/gemma-4-12b-it-GGUF", "ggml-org/gemma-4-12b-it-GGUF"),
        patterns=("*Q4_K_M*.gguf",),
        thinking_mode="enable_thinking",
    ),
    T4ModelSpec(
        key="bonsai2.5-27b_q2",
        repos=("prism-ml/Ternary-Bonsai-2.5-27B-GGUF",),
        patterns=("*-Q2_0.gguf",),
        thinking_mode="enable_thinking",
    ),
    T4ModelSpec(
        key="qwen3.5-9b_q8",
        repos=("unsloth/Qwen3.5-9B-GGUF",),
        patterns=("*Q8_0*.gguf",),
        thinking_mode="enable_thinking",
        requires_high_ram=False,
    ),
    T4ModelSpec(
        key="phi4-14b_q4",
        repos=("unsloth/phi-4-GGUF", "bartowski/phi-4-GGUF"),
        patterns=("*Q4_K_M*.gguf",),
        thinking_mode="direct_only",
    ),
    T4ModelSpec(
        key="gemma4-26b-a4b_q4",
        repos=("unsloth/gemma-4-26B-A4B-it-GGUF", "ggml-org/gemma-4-26B-A4B-it-GGUF"),
        patterns=("*Q4_K_M*.gguf",),
        thinking_mode="enable_thinking",
        n_cpu_moe=14,
        requires_high_ram=True,
    ),
    T4ModelSpec(
        key="inkling2-mini_q4",
        repos=("bartowski/Inkling-2-Mini-GGUF", "unsloth/Inkling-2-Mini-GGUF"),
        patterns=("*Q4_K_M*.gguf", "Mainline_Support/*Q4_K*.gguf", "*Q4_K*.gguf"),
        thinking_mode="reasoning_effort",
        n_cpu_moe=14,
        requires_high_ram=True,
    ),
    T4ModelSpec(
        key="granite4-h-small_q4",
        repos=("ibm-granite/granite-4.0-h-small-GGUF", "ibm-granite/granite-4.0-h-tiny-GGUF"),
        patterns=("*Q4_K_M*.gguf",),
        thinking_mode="direct_only",
        n_cpu_moe=22,
        requires_high_ram=True,
    ),
)

MODEL_BY_KEY: dict[str, T4ModelSpec] = {m.key: m for m in T4_STUDY_MODELS}


def log(msg: str) -> None:
    print(f"[{time.strftime('%H:%M:%S')}] {msg}", flush=True)


def get_system_resources() -> dict[str, Any]:
    res = subprocess.run(["nvidia-smi"], capture_output=True, text=True, check=False)
    out = res.stdout or res.stderr
    m_cuda = re.search(r"CUDA Version:\s*([0-9]+\.[0-9]+)", out)
    cuda_ver = m_cuda.group(1) if m_cuda else "12.8"
    mem_gb = 12.0
    try:
        for line in Path("/proc/meminfo").read_text().splitlines():
            if line.startswith("MemTotal:"):
                kb = int(line.split()[1])
                mem_gb = round(kb / (1024 * 1024), 2)
                break
    except Exception:
        pass
    disk_gb = round(shutil.disk_usage("/tmp").free / 1e9, 2)
    log(f"Systemcheck: CUDA={cuda_ver} | Host-RAM={mem_gb} GB | /tmp frei={disk_gb} GB")
    log(f"nvidia-smi:\n{out[:700]}")
    return {"cuda_ver": cuda_ver, "ram_gb": mem_gb, "disk_gb": disk_gb}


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
    raise RuntimeError("Kein ggml-org/llama.cpp Ubuntu-x64-CUDA Release gefunden.")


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
    resp = httpx.get(
        "https://api.github.com/repos/ggml-org/llama.cpp/releases?per_page=15",
        headers={"Accept": "application/vnd.github+json"},
        timeout=30.0,
    )
    resp.raise_for_status()
    tag_name, main_asset, cudart_asset = select_llama_cuda_assets(resp.json(), cuda_ver)
    to_download = [main_asset] + ([cudart_asset] if cudart_asset else [])
    log(f"llama.cpp Release: {tag_name} -> {[a['name'] for a in to_download]}")

    for asset in to_download:
        tgz_path = bin_root / asset["name"]
        with httpx.stream("GET", asset["browser_download_url"], follow_redirects=True, timeout=180.0) as r:
            r.raise_for_status()
            with tgz_path.open("wb") as fh:
                for chunk in r.iter_bytes(chunk_size=1024 * 1024):
                    fh.write(chunk)
        with tarfile.open(tgz_path, "r:gz") as tar:
            tar.extractall(bin_root)
        tgz_path.unlink(missing_ok=True)

    srv = list(bin_root.rglob("llama-server"))[0]
    srv.chmod(0o755)
    env = os.environ.copy()
    lib_dirs = {str(p.parent) for p in bin_root.rglob("*.so*")}
    lib_dirs.add(str(srv.parent))
    env["LD_LIBRARY_PATH"] = ":".join(sorted(lib_dirs)) + ":" + env.get("LD_LIBRARY_PATH", "")
    ver = subprocess.run([str(srv), "--version"], env=env, capture_output=True, text=True, check=False)
    log(f"llama-server --version (rc={ver.returncode}): {(ver.stdout or ver.stderr).strip()[:240]}")
    if ver.returncode != 0:
        raise RuntimeError(f"llama-server Starttest fehlgeschlagen: {ver.stderr}")
    return srv, env


def _select_gguf_file(repo_files: list[str], patterns: tuple[str, ...]) -> list[str]:
    ggufs = [
        f
        for f in repo_files
        if f.lower().endswith(".gguf") and "mmproj" not in f.lower() and "imatrix" not in f.lower()
    ]
    for pat in patterns:
        pat_low = pat.lower()
        matches = [
            f
            for f in ggufs
            if fnmatch.fnmatch(f.lower(), pat_low) or fnmatch.fnmatch(Path(f).name.lower(), pat_low)
        ]
        if matches:
            min_depth = min(len(Path(m).parts) for m in matches)
            return sorted(m for m in matches if len(Path(m).parts) == min_depth)
    return []


def download_model_gguf(spec: T4ModelSpec, model_dir: Path) -> Path:
    from huggingface_hub import HfApi, hf_hub_download

    hf_token = os.environ.get("HF_TOKEN") or None
    api = HfApi(token=hf_token)
    if model_dir.exists():
        shutil.rmtree(model_dir, ignore_errors=True)
    model_dir.mkdir(parents=True, exist_ok=True)

    for repo_id in spec.repos:
        try:
            files = api.list_repo_files(repo_id=repo_id, repo_type="model", token=hf_token)
            selected = _select_gguf_file(files, spec.patterns)
            if not selected:
                continue
            local_paths: list[Path] = []
            for rel_path in selected:
                t0 = time.perf_counter()
                log(f"[{spec.key}] Lade {repo_id}/{rel_path} ...")
                dl_path = hf_hub_download(
                    repo_id=repo_id,
                    filename=rel_path,
                    local_dir=str(model_dir),
                    token=hf_token,
                )
                p = Path(dl_path)
                size_gb = round(p.stat().st_size / 1e9, 2)
                log(f"[{spec.key}] Geladen: {p.name} ({size_gb} GB) in {round(time.perf_counter() - t0, 1)}s")
                local_paths.append(p)
            # Bei Shards die erste Shard-Datei (-00001-of-...) zurückgeben
            return sorted(local_paths)[0]
        except Exception as exc:
            log(f"[{spec.key}] Repo-Fallback nach Fehler bei {repo_id}: {exc}")

    raise RuntimeError(f"Konnte kein passendes GGUF für {spec.key} laden ({spec.repos}).")


def start_llama_server(
    srv: Path,
    env: dict[str, str],
    model_path: Path,
    log_path: Path,
    *,
    ctx_size: int,
    reasoning_budget: int,
    n_cpu_moe: int | None = None,
    no_mmap: bool = False,
) -> tuple[subprocess.Popen[bytes], float]:
    cmd = [
        str(srv),
        "-m", str(model_path),
        "--host", "127.0.0.1",
        "--port", "18080",
        "-ngl", "99",
        "-np", "1",
        "-c", str(ctx_size),
        "-fa", "on",
        "-ctk", "q8_0",
        "-ctv", "q8_0",
        "--jinja",
        "--reasoning-format", "auto",
        "--reasoning-budget", str(reasoning_budget),
    ]
    if n_cpu_moe is not None:
        cmd.extend(["--n-cpu-moe", str(n_cpu_moe)])
    if no_mmap:
        cmd.append("--no-mmap")

    t0 = time.perf_counter()
    log_f = log_path.open("wb")
    proc = subprocess.Popen(cmd, env=env, stdout=log_f, stderr=subprocess.STDOUT)
    deadline = time.monotonic() + 240.0
    try:
        while time.monotonic() < deadline:
            if proc.poll() is not None:
                log_f.close()
                txt = log_path.read_text(errors="replace")
                raise RuntimeError(f"llama-server beendet (rc={proc.returncode}):\n{txt[-1400:]}")
            try:
                r = httpx.get("http://127.0.0.1:18080/health", timeout=2.0)
                if r.status_code == 200:
                    return proc, round(time.perf_counter() - t0, 2)
            except Exception:
                pass
            time.sleep(1.5)
    except Exception:
        proc.kill()
        proc.wait()
        if not log_f.closed:
            log_f.close()
        raise
    proc.kill()
    proc.wait()
    log_f.close()
    raise TimeoutError(f"llama-server Healthcheck-Timeout:\n{log_path.read_text(errors='replace')[-1400:]}")


def stop_server(proc: subprocess.Popen[bytes] | None) -> None:
    if proc is None:
        return
    proc.terminate()
    try:
        proc.wait(timeout=15)
    except subprocess.TimeoutExpired:
        proc.kill()
        proc.wait()


def arm_request_kwargs(spec: T4ModelSpec, arm: str) -> dict[str, Any]:
    if spec.thinking_mode == "enable_thinking":
        return {"chat_template_kwargs": {"enable_thinking": arm == "think"}}
    if spec.thinking_mode == "reasoning_effort":
        effort = "high" if arm == "think" else "none"
        return {"chat_template_kwargs": {"reasoning_effort": effort}}
    return {}


def probe_server_arm(spec: T4ModelSpec, arm: str, max_tokens: int) -> dict[str, Any]:
    from openai import OpenAI

    client = OpenAI(api_key="sk-local", base_url="http://127.0.0.1:18080/v1")
    extra_body = arm_request_kwargs(spec, arm)
    prompt = "Compute 17 * 24 + 19 and return a concise answer."
    t0 = time.perf_counter()
    r_chunks: list[str] = []
    c_chunks: list[str] = []
    finish_reason = None
    usage_dict: dict[str, Any] = {}
    stream = client.chat.completions.create(
        model=f"{spec.key}_{arm}",
        messages=[
            {"role": "system", "content": "Be concise and accurate."},
            {"role": "user", "content": prompt},
        ],
        max_tokens=max_tokens,
        temperature=0.0,
        stream=True,
        stream_options={"include_usage": True},
        extra_body=extra_body or None,
    )
    for ev in stream:
        u = getattr(ev, "usage", None)
        if u:
            usage_dict = {
                "prompt_tokens": getattr(u, "prompt_tokens", None),
                "completion_tokens": getattr(u, "completion_tokens", None),
            }
        ch = getattr(ev, "choices", None) or []
        if ch:
            if getattr(ch[0], "finish_reason", None):
                finish_reason = ch[0].finish_reason
            d = getattr(ch[0], "delta", None)
            if d:
                rc = getattr(d, "reasoning_content", None) or getattr(d, "reasoning", None)
                if rc:
                    r_chunks.append(rc)
                cc = getattr(d, "content", None)
                if cc:
                    c_chunks.append(cc)
    elapsed_ms = round((time.perf_counter() - t0) * 1000.0, 1)
    r_txt = "".join(r_chunks)
    c_txt = "".join(c_chunks)
    return {
        "model": spec.key,
        "arm": arm,
        "elapsed_ms": elapsed_ms,
        "finish_reason": finish_reason,
        "usage": usage_dict,
        "reasoning_len": len(r_txt),
        "content_len": len(c_txt),
        "reasoning_head": r_txt[:160],
        "content_head": c_txt[:220],
    }


def run_smoke_test(srv: Path, env: dict[str, str], sys_info: dict[str, Any], thinking_budget: int) -> None:
    test_keys = ["qwen3.5-4b_q4", "gemma4-e4b_q4"]
    if sys_info["ram_gb"] >= 24.0:
        test_keys.extend(["gemma4-26b-a4b_q4", "inkling2-mini_q4"])

    report: list[dict[str, Any]] = []
    for key in test_keys:
        spec = MODEL_BY_KEY[key]
        model_dir = Path(f"/tmp/hf_smoke_{key}")
        try:
            gguf = download_model_gguf(spec, model_dir)
            for arm, budget, max_tok in (
                ("direct", 0, 512),
                ("think", thinking_budget, 1536),
            ):
                if spec.thinking_mode == "direct_only" and arm == "think":
                    continue
                proc = None
                try:
                    proc, startup_s = start_llama_server(
                        srv,
                        env,
                        gguf,
                        Path(f"/tmp/smoke_{key}_{arm}.log"),
                        ctx_size=spec.ctx_size,
                        reasoning_budget=budget,
                        n_cpu_moe=spec.n_cpu_moe,
                    )
                    probe = probe_server_arm(spec, arm, max_tokens=max_tok)
                    probe["server_startup_s"] = startup_s
                    log(f"SMOKE {key} [{arm}]: {json.dumps(probe, ensure_ascii=False)}")
                    report.append(probe)
                finally:
                    stop_server(proc)
        except Exception as exc:
            err = {"model": key, "error": str(exc)}
            log(f"SMOKE ERROR {key}: {exc}")
            report.append(err)
        finally:
            shutil.rmtree(model_dir, ignore_errors=True)

    Path("/tmp/smoke_test_report.json").write_text(json.dumps(report, indent=2, ensure_ascii=False))
    log("=== SMOKE_TEST_DONE ===")


def count_ok_rows(jsonl_path: Path) -> int:
    if not jsonl_path.exists():
        return 0
    done = set()
    for line in jsonl_path.read_text(encoding="utf-8").splitlines():
        if line.strip():
            try:
                rec = json.loads(line)
                if rec.get("task_id") and not rec.get("error"):
                    done.add(rec["task_id"])
            except json.JSONDecodeError:
                pass
    return len(done)


def summarize_results(results_dir: Path, run_meta: dict[str, Any]) -> None:
    rows: list[dict[str, Any]] = []
    for jp in sorted(results_dir.glob("*.jsonl")):
        if jp.name.startswith("judge_") or jp.name == "judgements.jsonl":
            continue
        recs: list[dict[str, Any]] = []
        for line in jp.read_text(encoding="utf-8").splitlines():
            if line.strip():
                try:
                    recs.append(json.loads(line))
                except json.JSONDecodeError:
                    pass
        if not recs:
            continue
        run_key = recs[0].get("model") or jp.stem
        ok_recs = [r for r in recs if not r.get("error")]
        err_recs = [r for r in recs if r.get("error")]
        ttfts = sorted(r["ttft_ms"] for r in ok_recs if r.get("ttft_ms") is not None)
        ttfas = sorted(r["ttfa_ms"] for r in ok_recs if r.get("ttfa_ms") is not None)
        totals = sorted(r["total_latency_ms"] for r in ok_recs if r.get("total_latency_ms") is not None)
        speeds = sorted(r["decode_tokens_per_sec"] for r in ok_recs if r.get("decode_tokens_per_sec") is not None)
        vrams = [r["peak_vram_mb"] for r in ok_recs if r.get("peak_vram_mb") is not None]
        rtoks = [r.get("reasoning_tokens") or 0 for r in ok_recs]
        ctoks = [r.get("completion_tokens") or 0 for r in ok_recs]
        meta = run_meta.get(run_key, {})
        p95_ttft = ttfts[min(len(ttfts) - 1, int(0.95 * len(ttfts)))] if ttfts else None
        rows.append({
            "model": run_key,
            "status": meta.get("status", "ok" if ok_recs else "empty"),
            "ok_count": len(ok_recs),
            "non_empty_count": sum(1 for r in ok_recs if (r.get("response_text") or "").strip()),
            "error_count": len(err_recs),
            "median_ttft_ms": round(statistics.median(ttfts), 1) if ttfts else None,
            "median_ttfa_ms": round(statistics.median(ttfas), 1) if ttfas else None,
            "p95_ttft_ms": round(p95_ttft, 1) if p95_ttft is not None else None,
            "median_total_ms": round(statistics.median(totals), 1) if totals else None,
            "median_tok_per_s": round(statistics.median(speeds), 2) if speeds else None,
            "avg_reasoning_tokens": round(statistics.mean(rtoks), 1) if rtoks else None,
            "avg_completion_tokens": round(statistics.mean(ctoks), 1) if ctoks else None,
            "max_vram_mb": max(vrams) if vrams else None,
            "server_startup_s": meta.get("server_startup_s"),
            "error": meta.get("error"),
        })

    (results_dir / "pilot_t4_thinking_summary.json").write_text(
        json.dumps(rows, indent=2, ensure_ascii=False), encoding="utf-8"
    )
    if rows:
        with (results_dir / "pilot_t4_thinking_summary.csv").open("w", newline="", encoding="utf-8") as fh:
            writer = csv.DictWriter(fh, fieldnames=list(rows[0].keys()))
            writer.writeheader()
            writer.writerows(rows)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--smoke-test", action="store_true")
    parser.add_argument("--dry-run", action="store_true")
    parser.add_argument("--models", type=str, default="qwen3.5-4b_q4,gemma4-e4b_q4,qwen3.5-9b_q4,gemma4-12b_q4,bonsai2.5-27b_q2,qwen3.5-9b_q8,phi4-14b_q4")
    parser.add_argument("--arms", type=str, default="direct,think")
    parser.add_argument("--tasks", type=str, default="cuad,qmsum,finqa,tatqa,germandpr,avemio_hard")
    parser.add_argument("--n-per-task", type=int, default=10)
    parser.add_argument("--direct-max-tokens", type=int, default=2048)
    parser.add_argument("--think-max-tokens", type=int, default=4096)
    parser.add_argument("--thinking-budget", type=int, default=2560)
    parser.add_argument("--data-dir", type=Path, default=Path("/tmp/pilot_data"))
    parser.add_argument("--items-file", type=Path, default=None)
    parser.add_argument("--results-dir", type=Path, default=Path("/tmp/t4_thinking_results"))
    parser.add_argument("--bench-script", type=Path, default=Path("/tmp/run_benchmark.py"))
    if len(sys.argv) >= 3 and sys.argv[1] == "-f" and sys.argv[2].endswith(".json"):
        args = parser.parse_args([])
    else:
        args = parser.parse_args()

    model_keys = [m.strip() for m in args.models.split(",") if m.strip()]
    unknown = [m for m in model_keys if m not in MODEL_BY_KEY]
    if unknown:
        raise SystemExit(f"Unbekannte Modelle: {unknown}. Erlaubt: {list(MODEL_BY_KEY)}")
    arms = [a.strip() for a in args.arms.split(",") if a.strip()]
    tasks = [t.strip() for t in args.tasks.split(",") if t.strip()]

    if args.dry_run:
        print(json.dumps({
            "models": model_keys,
            "arms": arms,
            "tasks": tasks,
            "n_per_task": args.n_per_task,
            "direct_max_tokens": args.direct_max_tokens,
            "think_max_tokens": args.think_max_tokens,
            "thinking_budget": args.thinking_budget,
            "results_dir": str(args.results_dir),
        }, indent=2))
        return

    sys_info = get_system_resources()
    srv, env = setup_llama_server(sys_info["cuda_ver"])

    if args.smoke_test:
        run_smoke_test(srv, env, sys_info, args.thinking_budget)
        return

    args.results_dir.mkdir(parents=True, exist_ok=True)
    expected_total = len(tasks) * args.n_per_task
    run_meta: dict[str, Any] = {}

    for key in model_keys:
        spec = MODEL_BY_KEY[key]
        if spec.requires_high_ram and sys_info["ram_gb"] < 24.0:
            log(f"[{key}] Übersprungen: benötigt High-RAM ({sys_info['ram_gb']} GB vorhanden).")
            continue

        planned_arms = ["direct"] if spec.thinking_mode == "direct_only" else arms
        pending_arms = [
            arm
            for arm in planned_arms
            if count_ok_rows(args.results_dir / f"{key}_{arm}.jsonl") < expected_total
        ]
        if not pending_arms:
            log(f"[{key}] Alle Arme bereits komplett (>= {expected_total} OK) -> überspringe.")
            continue

        model_dir = Path(f"/tmp/hf_model_{key}")
        try:
            gguf = download_model_gguf(spec, model_dir)
            for arm in pending_arms:
                run_key = f"{key}_{arm}"
                max_tok = args.think_max_tokens if arm == "think" else args.direct_max_tokens
                budget = args.thinking_budget if arm == "think" else 0
                extra_body = arm_request_kwargs(spec, arm)
                srv_log = Path(f"/tmp/llama_server_{run_key}.log")
                proc = None
                try:
                    proc, startup_s = start_llama_server(
                        srv,
                        env,
                        gguf,
                        srv_log,
                        ctx_size=spec.ctx_size,
                        reasoning_budget=budget,
                        n_cpu_moe=spec.n_cpu_moe,
                        no_mmap=False,
                    )
                    probe = probe_server_arm(spec, arm, max_tokens=192)
                    log(f"[{run_key}] Warmup OK in {startup_s}s: {json.dumps(probe, ensure_ascii=False)}")

                    cmd = [
                        sys.executable, str(args.bench_script),
                        "--backend", "local",
                        "--model", run_key,
                        "--base-url", "http://127.0.0.1:18080/v1",
                        "--data-dir", str(args.data_dir),
                        "--out-dir", str(args.results_dir),
                        "--run-name", run_key,
                        "--tasks", ",".join(tasks),
                        "--n-per-task", str(args.n_per_task),
                        "--seed", "42",
                        "--max-tokens", str(max_tok),
                        "--max-context-chars", "14000",
                        "--temperature", "0.0",
                    ]
                    if args.items_file is not None and args.items_file.exists():
                        cmd.extend(["--items-file", str(args.items_file)])
                    if extra_body:
                        cmd.extend(["--extra-body-json", json.dumps(extra_body)])
                    res = subprocess.run(cmd, check=False)
                    run_meta[run_key] = {
                        "status": "ok" if res.returncode == 0 else f"bench_rc_{res.returncode}",
                        "server_startup_s": startup_s,
                    }
                except Exception as exc:
                    log(f"[{run_key}] FEHLER: {exc}")
                    run_meta[run_key] = {"status": "error", "error": str(exc)}
                finally:
                    stop_server(proc)
                    summarize_results(args.results_dir, run_meta)
        except Exception as exc:
            log(f"[{key}] Download-/Ladefehler: {exc}")
            for arm in pending_arms:
                run_meta[f"{key}_{arm}"] = {"status": "error", "error": str(exc)}
            summarize_results(args.results_dir, run_meta)
        finally:
            shutil.rmtree(model_dir, ignore_errors=True)
            # Markierungsdatei für inkrementellen Supervisor-Download schreiben
            marker = args.results_dir / f".done_{key}"
            marker.write_text(str(time.time()), encoding="utf-8")

    summarize_results(args.results_dir, run_meta)
    log("=== T4_THINKING_STUDY_DONE ===")


if __name__ == "__main__":
    main()
