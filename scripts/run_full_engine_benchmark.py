"""Orchestrator für Phase A (Engine-Battle), Phase B (Full Run 2021-2026) & Lane 2 (pi-Micro-Harness).

Wird primär direkt aus full_run_colab.ipynb importiert (mit tqdm.notebook-Progress-Callback
und Drive-Checkpointing). Enthält zusätzlich einen kompakten CLI-Wrapper für lokale --dry-run-Tests.
"""

from __future__ import annotations

import argparse
import gzip
import json
import sys
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Callable

if __package__ in (None, ""):
    sys.path.insert(0, str(Path(__file__).resolve().parent))

from engines import EngineSpec, get_adapter
from micro_qa_harness import LocalDocCorpus, run_micro_harness_item
from run_benchmark import BenchmarkItem, query_vram_used_mb, read_linux_proc_telemetry, run_single_item

# Standard-Phase-A-Matrix: Engine-Battle auf modernen Modellen (kein qwen4exp auf Legacy-2K!)
PHASE_A_DEFAULT_MATRIX: list[dict[str, Any]] = [
    {"engine": "strata", "model_id": "Qwen4-35B-A3B-GSQ-RCO", "arm": "sm75_perf_on", "context_size": 32768, "extra_env": {"STRATA_SM75_PERF": "1"}},
    {"engine": "strata", "model_id": "Qwen4-35B-A3B-GSQ-RCO", "arm": "sm75_perf_off", "context_size": 32768, "extra_env": {"STRATA_SM75_PERF": "0"}},
    {"engine": "ninfer", "model_id": "Qwen4-35B-A3B-GSQ-RCO", "arm": "disk_ngram", "context_size": 32768, "extra_env": {"NINFER_EXPERT_RESIDENCY": "host", "NINFER_NGRAM_RESIDENCY": "disk"}},
    {"engine": "ninfer", "model_id": "Bonsai-2.5-Looped", "arm": "looped_t3", "context_size": 32768, "extra_env": {"NINFER_EXPERT_RESIDENCY": "device", "NINFER_NGRAM_RESIDENCY": "disk"}},
    {"engine": "tinycoder", "model_id": "Inkling-2-Mini", "arm": "inkling_gpu", "context_size": 32768, "extra_env": {"TINYCODER_INKLING_GPU": "1"}},
    {"engine": "tinycoder", "model_id": "Qwen4-35B-A3B-GSQ-RCO", "arm": "full_ctx_skip_check", "context_size": 32768, "extra_env": {}},
    {"engine": "ik_llama", "model_id": "Qwen4-35B-A3B-GSQ-RCO", "arm": "hybrid_no_rtr", "context_size": 32768, "extra_env": {"IK_N_CPU_MOE": "16"}},
    {"engine": "exllamav3", "model_id": "Qwen3.5-27B-EXL3", "arm": "exl3_q8kv", "context_size": 32768, "extra_env": {"EXL3_CACHE_MODE": "Q8"}},
    {"engine": "llama_cpp", "model_id": "Qwen4-35B-A3B-GSQ-RCO", "arm": "ref_anchor", "context_size": 32768, "extra_env": {"LLAMA_N_CPU_MOE": "16"}},
]

PHASE_B_WAVES: dict[str, list[dict[str, Any]]] = {
    "wave0_legacy_2021_2022": [
        {"year": 2021, "model_id": "EleutherAI/gpt-j-6b", "engine": "hf_bridge", "lane": "legacy_2k", "context_size": 2048},
        {"year": 2022, "model_id": "facebook/opt-6.7b", "engine": "hf_bridge", "lane": "legacy_2k", "context_size": 2048},
        {"year": 2022, "model_id": "bigscience/bloomz-7b1", "engine": "hf_bridge", "lane": "legacy_2k", "context_size": 2048},
    ],
    "wave1_2023": [
        {"year": 2023, "model_id": "Mistral-7B-Instruct-v0.1", "engine": "llama_cpp", "lane": "legacy_2k", "context_size": 2048},
        {"year": 2023, "model_id": "Llama-2-13B-Chat", "engine": "llama_cpp", "lane": "legacy_2k", "context_size": 2048},
    ],
    "wave2_2024": [
        {"year": 2024, "model_id": "Llama-3.1-8B-Instruct", "engine": "llama_cpp", "lane": "lane1_single_turn", "context_size": 32768},
        {"year": 2024, "model_id": "Qwen2.5-14B-Instruct", "engine": "llama_cpp", "lane": "lane1_single_turn", "context_size": 32768},
    ],
    "wave3_2025_2026": [
        {"year": 2025, "model_id": "Qwen3.5-9B", "engine": "llama_cpp", "lane": "lane1_single_turn", "context_size": 65536},
        {"year": 2026, "model_id": "Gemma4-12B", "engine": "ik_llama", "lane": "lane1_single_turn", "context_size": 65536},
        {"year": 2026, "model_id": "Bonsai-2.5-Looped", "engine": "ninfer", "lane": "lane1_single_turn", "context_size": 65536},
        {"year": 2026, "model_id": "Qwen4-35B-A3B", "engine": "strata", "lane": "lane1_single_turn", "context_size": 65536},
    ],
}


def load_items_gz(path: Path) -> list[dict[str, Any]]:
    raw = gzip.decompress(path.read_bytes()).decode("utf-8") if path.name.endswith(".gz") else path.read_text(encoding="utf-8")
    return json.loads(raw)


def load_done_ids(jsonl_path: Path) -> set[str]:
    done: set[str] = set()
    if not jsonl_path.exists():
        return done
    for line in jsonl_path.read_text(encoding="utf-8").splitlines():
        if not line.strip():
            continue
        try:
            rec = json.loads(line)
            if rec.get("task_id") and not rec.get("error"):
                done.add(rec["task_id"])
        except json.JSONDecodeError:
            pass
    return done


def build_item_corpus(raw_item: dict[str, Any], wiki_corpus: dict[str, dict[str, Any]]) -> LocalDocCorpus:
    docs: list[dict[str, str]] = list(raw_item.get("corpus_docs") or [])
    for did in raw_item.get("doc_ids") or []:
        art = wiki_corpus.get(did)
        if art and (art.get("text") or "").strip():
            docs.append({"doc_id": did, "title": art.get("title", did), "text": art["text"]})
    if not docs and raw_item.get("user_prompt"):
        docs.append({"doc_id": f"prompt_{raw_item['task_id']}", "title": raw_item["task_group"], "text": raw_item["user_prompt"]})
    return LocalDocCorpus(docs)


def plan_runs(
    *,
    phase: str,
    engines: list[str] | None = None,
    wave: str = "all",
    smoke: bool = False,
) -> list[dict[str, Any]]:
    """Erstellt die ausführbare Lauf-Liste für Phase A, Phase B oder Lane 2 (ohne Side-Effects)."""
    if phase == "phase_a":
        selected = [dict(r) for r in PHASE_A_DEFAULT_MATRIX if not engines or r["engine"] in engines]
        out = []
        for r in selected:
            adapter = get_adapter(r["engine"])
            spec = EngineSpec(
                engine=r["engine"],
                model_id=r["model_id"],
                model_path="",
                context_size=r["context_size"],
                lane="lane1_single_turn",
                arm=r["arm"],
                extra_env=r.get("extra_env", {}),
            )
            ok, reason = adapter.validate_spec(spec)
            out.append({**r, "run_key": f"{r['engine']}__{r['model_id']}__{r['arm']}", "eligible": ok, "skip_reason": reason, "max_items": 2 if smoke else None})
        return out
    if phase == "phase_b":
        waves = list(PHASE_B_WAVES.keys()) if wave == "all" else [wave]
        out = []
        for w in waves:
            for r in PHASE_B_WAVES.get(w, []):
                out.append({**r, "wave": w, "run_key": f"{r['engine']}__{r['model_id'].replace('/', '_')}__{r['lane']}", "eligible": True, "skip_reason": "", "max_items": 2 if smoke else None})
        return out
    if phase == "lane2":
        candidates = [
            {"engine": "strata", "model_id": "Qwen4-35B-A3B", "arm": "pi_harness", "lane": "lane2_pi_micro_harness", "context_size": 16384},
            {"engine": "ninfer", "model_id": "Bonsai-2.5-Looped", "arm": "pi_harness", "lane": "lane2_pi_micro_harness", "context_size": 16384},
            {"engine": "llama_cpp", "model_id": "Qwen3.5-9B", "arm": "pi_harness", "lane": "lane2_pi_micro_harness", "context_size": 16384},
        ]
        return [
            {**r, "run_key": f"{r['engine']}__{r['model_id']}__lane2_pi", "eligible": True, "skip_reason": "", "max_items": 2 if smoke else None}
            for r in candidates
            if not engines or r["engine"] in engines
        ]
    raise ValueError(f"Unbekannte Phase: {phase}")


def run_benchmark_against_server(
    *,
    base_url: str,
    api_model: str,
    run_key: str,
    raw_items: list[dict[str, Any]],
    out_dir: Path,
    lane: str = "lane1_single_turn",
    engine: str = "",
    engine_version: str = "",
    engine_flags: str = "",
    server_pid: int = 0,
    max_tokens: int = 4096,
    max_turns: int = 6,
    max_runtime_minutes: float = 0.0,
    wiki_corpus: dict[str, dict[str, Any]] | None = None,
    progress_cb: Callable[[int, int, dict[str, Any]], None] | None = None,
) -> Path:
    """Direkt aus Colab-Notebook aufrufbarer Runner mit Drive-Checkpointing & Auto-Stop."""
    from openai import OpenAI

    client = OpenAI(api_key="sk-local", base_url=base_url, timeout=180.0, max_retries=0)
    out_dir.mkdir(parents=True, exist_ok=True)
    out_file = out_dir / f"{run_key}.jsonl"
    done_ids = load_done_ids(out_file)
    t_start_run = time.time()
    wiki_map = wiki_corpus or {}

    with out_file.open("a", encoding="utf-8") as fh:
        for idx, raw in enumerate(raw_items, start=1):
            if max_runtime_minutes > 0 and (time.time() - t_start_run) >= max_runtime_minutes * 60.0:
                print(f"[Auto-Stop] MAX_RUNTIME_MINUTES={max_runtime_minutes} erreicht -> Checkpoint gespeichert.", flush=True)
                break
            if raw["task_id"] in done_ids:
                continue

            io_before = read_linux_proc_telemetry(server_pid if server_pid > 0 else None)
            if lane == "lane2_pi_micro_harness":
                corpus = build_item_corpus(raw, wiki_map)
                q_text = raw["user_prompt"].split("\n\nQuestion:\n")[-1].split("\n\nFrage:\n")[-1]
                res = run_micro_harness_item(
                    client=client,
                    model=api_model,
                    question=q_text,
                    corpus=corpus,
                    max_turns=max_turns,
                    max_tokens_per_turn=min(1536, max_tokens),
                )
                res.update(
                    {
                        "timestamp": datetime.now(timezone.utc).isoformat(),
                        "task_id": raw["task_id"],
                        "task_group": raw["task_group"],
                        "language": raw.get("language", ""),
                        "eval_type": raw.get("eval_type", "judge_ref"),
                        "gold_label": raw.get("gold_label", ""),
                        "choices": raw.get("choices"),
                        "reference_answer": raw.get("reference_answer", ""),
                        "peak_vram_mb": query_vram_used_mb(),
                    }
                )
            else:
                known = set(BenchmarkItem.__dataclass_fields__.keys())
                item = BenchmarkItem(**{k: v for k, v in raw.items() if k in known})
                res = run_single_item(
                    client=client,
                    model=api_model,
                    item=item,
                    max_tokens=max_tokens,
                    temperature=0.0,
                )

            io_after = read_linux_proc_telemetry(server_pid if server_pid > 0 else None)
            res["model"] = run_key
            res["run_name"] = run_key
            res["api_model"] = api_model
            res["lane"] = lane
            res["engine"] = engine
            res["engine_version"] = engine_version
            res["engine_flags"] = engine_flags
            res["proc_rss_mb"] = io_after["rss_mb"]
            res["proc_hwm_mb"] = io_after["hwm_mb"]
            if io_before["io_read_bytes"] is not None and io_after["io_read_bytes"] is not None:
                res["ssd_read_bytes_delta"] = max(0, io_after["io_read_bytes"] - io_before["io_read_bytes"])
            else:
                res["ssd_read_bytes_delta"] = None
            if io_before["majflt"] is not None and io_after["majflt"] is not None:
                res["majflt_delta"] = max(0, io_after["majflt"] - io_before["majflt"])
            else:
                res["majflt_delta"] = None

            fh.write(json.dumps(res, ensure_ascii=False) + "\n")
            fh.flush()
            if progress_cb is not None:
                progress_cb(idx, len(raw_items), res)
    return out_file


def main() -> None:
    p = argparse.ArgumentParser(description="Orchestrator für Phase A, Phase B und Lane 2.")
    p.add_argument("--phase", choices=("phase_a", "phase_b", "lane2"), required=True)
    p.add_argument("--engines", type=str, default="", help="Komma-getrennte Engine-Liste")
    p.add_argument("--wave", type=str, default="all")
    p.add_argument("--smoke", action="store_true")
    p.add_argument("--dry-run", action="store_true")
    args = p.parse_args()
    eng = [e.strip().lower() for e in args.engines.split(",") if e.strip()] or None
    planned = plan_runs(phase=args.phase, engines=eng, wave=args.wave, smoke=args.smoke)
    if args.dry_run:
        print(json.dumps({"phase": args.phase, "smoke": args.smoke, "runs": planned}, indent=2, ensure_ascii=False))
        return
    raise SystemExit("Live-Ausführung läuft primär über full_run_colab.ipynb (Zellen 4-6).")


if __name__ == "__main__":
    main()
