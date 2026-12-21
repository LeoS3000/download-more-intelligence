"""LLM-as-a-Judge Auswertung der Pilot-Antworten über GWDG SAIA (z. B. deepseek-v4.1-flash-1017).

Bewertet alle JSONL-Ergebnisse im angegebenen Verzeichnis mit JSONL-Checkpointing,
parallelen Workern und getrenntem Ausweis von referenzbasierten Aufgaben (cuad, finqa,
germandpr, avemio_hard) sowie referenzfreien Aufgaben (qmsum).
"""

from __future__ import annotations

import argparse
import csv
import json
import os
import random
import re
import statistics
import time
import threading
from concurrent.futures import ThreadPoolExecutor, as_completed
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from dotenv import load_dotenv
from openai import OpenAI

DEFAULT_MODEL = "deepseek-v4.1-flash-1017"
MODEL_ORDER = (
    "qwen3.5-4b_q4",
    "gemma4-e4b_q4",
    "qwen3.5-9b_q4",
    "qwen3.5-9b_q8",
    "gemma4-12b_q4",
    "phi4-14b_q4",
    "bonsai2.5-27b_q2",
    "bonsai2.5-looped_t3_direct",
    "bonsai2.5-looped_t3_think",
    "granite4-h-small_q4",
    "inkling2-mini_q4",
    "gemma4-26b-a4b_q4",
    "gemma4-26b-a4b_q4_l4moe",
    "granite4-h-small_q4_l4moe",
    "inkling2-mini_q4_l4moe",
    "gemma4-26b-a4b_q4_t4moe",
    "granite4-h-small_q4_t4moe",
    "inkling2-mini_q4_t4moe",
    "qwen3.5-397b-a17b",
    "mistral-large-4-1t-a52b",
    "gemma-4-31b-it",
    "glm-5.3-flash_effort_low",
    "glm-5.3-flash_effort_high",
    "glm-5.3-flash",
    "glm-5.3-flash_fullctx",
    "glm-5.3",
    "gpt-6.2-sol_medium",
    "gpt-6.2-sol_medium_fullctx",
    "deepseek-v4.1-flash-1017",
)
TASK_GROUPS = (
    "longbench_v2",
    "musique",
    "frames",
    "financebench",
    "cuad",
    "mmlu_pro",
    "avemio_hard",
    "bgb_law_qa",
    "finqa",
    "tatqa",
    "germandpr",
    "qmsum",
)

REF_SYSTEM_PROMPT = """You are a strict, impartial academic benchmark evaluator for enterprise LLM outputs.
Evaluate the Candidate Response against the Reference Answer for the given task.

Scoring rubric (integers 1 to 5):
- correctness: 5 = completely correct conclusion/numbers/facts matching reference; 4 = minor wording/rounding difference, core answer right; 3 = partially right or right setup but truncated/incomplete final answer; 2 = major factual/numerical error or wrong verdict; 1 = completely wrong, hallucinated, or refused.
- completeness: 5 = covers all key points/steps of reference; 3 = covers about half or cut off mid-answer; 1 = misses essential points.
- faithfulness: 5 = fully consistent with reference and correct language (EN/DE); 3 = minor unsupported extrapolation; 1 = contradicts reference or wrong language.
- overall: holistic usefulness score (1-5) for an enterprise knowledge worker.

Return ONLY valid JSON with exact keys:
{"correctness": int, "completeness": int, "faithfulness": int, "overall": int, "pass_strict": bool, "rationale": "max 25 words"}
Set pass_strict=true ONLY if correctness >= 4 and overall >= 4."""

NO_REF_SYSTEM_PROMPT = """You are a strict, impartial academic benchmark evaluator for meeting summarization outputs (no gold reference available).
Evaluate the Candidate Summary on standalone quality:
- correctness (use as coherence/clarity 1-5): clear, well-structured, logically coherent summary.
- completeness (use as specificity/detail 1-5): concrete actors, decisions, and points rather than generic filler.
- faithfulness (use as conciseness/style 1-5): concise, professional, not truncated mid-sentence.
- overall: holistic summary quality score (1-5).

Return ONLY valid JSON with exact keys:
{"correctness": int, "completeness": int, "faithfulness": int, "overall": int, "pass_strict": bool, "rationale": "max 25 words"}
Set pass_strict=true ONLY if overall >= 4."""


def extract_json_object(raw: str) -> dict[str, Any]:
    text = raw.strip()
    if text.startswith("```"):
        text = re.sub(r"^```(?:json)?\s*", "", text)
        text = re.sub(r"\s*```$", "", text)
    try:
        return json.loads(text)
    except json.JSONDecodeError:
        m = re.search(r"\{.*\}", text, flags=re.DOTALL)
        if not m:
            raise ValueError(f"Kein JSON-Objekt in Judge-Antwort: {text[:200]}")
        return json.loads(m.group(0))


def clamp_score(val: Any) -> int:
    try:
        iv = int(round(float(val)))
        return max(1, min(5, iv))
    except Exception:
        return 1


def load_pilot_items(results_dir: Path) -> list[dict[str, Any]]:
    discovered = sorted(
        p.stem for p in results_dir.glob("*.jsonl") if not p.name.startswith("judge_")
    )
    order_rank = {m: i for i, m in enumerate(MODEL_ORDER)}
    ordered_keys = sorted(discovered, key=lambda k: (order_rank.get(k, 999), k))

    items: list[dict[str, Any]] = []
    for key in ordered_keys:
        p = results_dir / f"{key}.jsonl"
        for line in p.read_text(encoding="utf-8").splitlines():
            if not line.strip():
                continue
            rec = json.loads(line)
            if rec.get("error"):
                continue
            if rec.get("eval_type") == "mcq_exact":
                continue
            items.append(rec)
    return items


def judge_one(
    client: OpenAI,
    judge_model: str,
    rec: dict[str, Any],
    max_retries: int = 6,
    request_delay: float = 0.0,
    stop_event: threading.Event | None = None,
) -> dict[str, Any] | None:
    if stop_event is not None and stop_event.is_set():
        return None
    ref = (rec.get("reference_answer") or "").strip()
    has_ref = bool(ref)
    resp_text = (rec.get("response_text") or "").strip()

    if has_ref:
        sys_prompt = REF_SYSTEM_PROMPT
        user_prompt = (
            f"Task ID: {rec['task_id']}\n"
            f"Task Group: {rec['task_group']} | Expected Language: {rec.get('language', 'EN')}\n\n"
            f"--- REFERENCE ANSWER ---\n{ref[:5000]}\n\n"
            f"--- CANDIDATE RESPONSE ---\n{resp_text[:5000]}"
        )
    else:
        sys_prompt = NO_REF_SYSTEM_PROMPT
        user_prompt = (
            f"Task ID: {rec['task_id']}\n"
            f"Task Group: {rec['task_group']} | Expected Language: {rec.get('language', 'EN')}\n\n"
            f"--- CANDIDATE SUMMARY ---\n{resp_text[:5000]}"
        )

    last_err: str | None = None
    for attempt in range(1, max_retries + 1):
        try:
            t0 = time.perf_counter()
            completion = client.chat.completions.create(
                model=judge_model,
                messages=[
                    {"role": "system", "content": sys_prompt},
                    {"role": "user", "content": user_prompt},
                ],
                temperature=0.0,
                max_tokens=300,
                extra_body={"chat_template_kwargs": {"enable_thinking": False}},
            )
            elapsed_ms = round((time.perf_counter() - t0) * 1000.0, 1)
            raw_content = completion.choices[0].message.content or ""
            parsed = extract_json_object(raw_content)
            corr = clamp_score(parsed.get("correctness"))
            comp = clamp_score(parsed.get("completeness"))
            faith = clamp_score(parsed.get("faithfulness"))
            overall = clamp_score(parsed.get("overall"))
            pass_strict = bool(parsed.get("pass_strict", corr >= 4 and overall >= 4))
            if has_ref:
                pass_strict = corr >= 4 and overall >= 4
            else:
                pass_strict = overall >= 4
            if request_delay > 0:
                time.sleep(request_delay)
            return {
                "timestamp": datetime.now(timezone.utc).isoformat(),
                "judge_model": judge_model,
                "model": rec["model"],
                "task_id": rec["task_id"],
                "task_group": rec["task_group"],
                "language": rec.get("language", ""),
                "has_reference": has_ref,
                "correctness": corr,
                "completeness": comp,
                "faithfulness": faith,
                "overall": overall,
                "pass_strict": pass_strict,
                "rationale": str(parsed.get("rationale", ""))[:300],
                "judge_latency_ms": elapsed_ms,
                "error": None,
            }
        except Exception as exc:
            last_err = f"{type(exc).__name__}: {exc}"
            err_low = last_err.lower()
            if "per day" in err_low or "daily" in err_low:
                break
            if attempt < max_retries:
                is_rl = "429" in err_low or "rate" in err_low or "limit" in err_low
                base_wait = 6.0 * (2 ** (attempt - 1)) if is_rl else 2.5 * attempt
                wait_s = min(90.0, base_wait) + random.uniform(0.5, 2.5)
                time.sleep(wait_s)

    return {
        "timestamp": datetime.now(timezone.utc).isoformat(),
        "judge_model": judge_model,
        "model": rec["model"],
        "task_id": rec["task_id"],
        "task_group": rec["task_group"],
        "language": rec.get("language", ""),
        "has_reference": has_ref,
        "correctness": None,
        "completeness": None,
        "faithfulness": None,
        "overall": None,
        "pass_strict": False,
        "rationale": "",
        "judge_latency_ms": None,
        "error": last_err,
    }


def summarize(results_dir: Path, judge_jsonl: Path, judge_model: str) -> None:
    perf_by_model: dict[str, dict[str, Any]] = {}
    # Rohe JSONL-Metriken als Fallback/Ergänzung (z. B. ttfa_ms, reasoning_tokens)
    for jp in sorted(results_dir.glob("*.jsonl")):
        if jp.name.startswith("judge_") or jp.name == "judgements.jsonl":
            continue
        raw_recs = []
        for line in jp.read_text(encoding="utf-8").splitlines():
            if line.strip():
                try:
                    raw_recs.append(json.loads(line))
                except json.JSONDecodeError:
                    pass
        ok_recs = [r for r in raw_recs if not r.get("error")]
        if not ok_recs:
            continue
        m_name = ok_recs[0].get("model") or jp.stem
        ttfts = [r["ttft_ms"] for r in ok_recs if r.get("ttft_ms") is not None]
        ttfas = [r["ttfa_ms"] for r in ok_recs if r.get("ttfa_ms") is not None]
        totals = [r["total_latency_ms"] for r in ok_recs if r.get("total_latency_ms") is not None]
        speeds = [r["decode_tokens_per_sec"] for r in ok_recs if r.get("decode_tokens_per_sec") is not None]
        vrams = [r["peak_vram_mb"] for r in ok_recs if r.get("peak_vram_mb") is not None]
        rtoks = [r.get("reasoning_tokens") for r in ok_recs if r.get("reasoning_tokens") is not None]
        ctoks = [r.get("completion_tokens") for r in ok_recs if r.get("completion_tokens") is not None]
        perf_by_model[m_name] = {
            "median_ttft_ms": round(statistics.median(ttfts), 1) if ttfts else None,
            "median_ttfa_ms": round(statistics.median(ttfas), 1) if ttfas else None,
            "median_total_ms": round(statistics.median(totals), 1) if totals else None,
            "median_tok_per_s": round(statistics.median(speeds), 2) if speeds else None,
            "max_vram_mb": max(vrams) if vrams else None,
            "avg_reasoning_tokens": round(statistics.mean(rtoks), 1) if rtoks else None,
            "avg_completion_tokens": round(statistics.mean(ctoks), 1) if ctoks else None,
        }

    for perf_path in sorted(results_dir.glob("*_summary.json")):
        if perf_path.name.startswith("judge_"):
            continue
        loaded = json.loads(perf_path.read_text(encoding="utf-8"))
        if isinstance(loaded, list):
            for row in loaded:
                if isinstance(row, dict) and row.get("model"):
                    merged = dict(perf_by_model.get(row["model"], {}))
                    merged.update({k: v for k, v in row.items() if v is not None})
                    perf_by_model[row["model"]] = merged

    by_key: dict[tuple[str, str], dict[str, Any]] = {}
    for line in judge_jsonl.read_text(encoding="utf-8").splitlines():
        if line.strip():
            rec = json.loads(line)
            k = (rec.get("model", ""), rec.get("task_id", ""))
            prev = by_key.get(k)
            if prev is None or (prev.get("error") and not rec.get("error")):
                by_key[k] = rec
    rows = list(by_key.values())

    present_groups_set = {r.get("task_group") for r in rows if r.get("task_group")}
    active_groups = [tg for tg in TASK_GROUPS if tg in present_groups_set] + sorted(
        tg for tg in present_groups_set if tg not in TASK_GROUPS
    )

    order_rank = {m: i for i, m in enumerate(MODEL_ORDER)}
    present_models = sorted({r["model"] for r in rows}, key=lambda k: (order_rank.get(k, 999), k))
    summary: list[dict[str, Any]] = []
    for model in present_models:
        m_rows = [r for r in rows if r["model"] == model and not r.get("error")]
        err_rows = [r for r in rows if r["model"] == model and r.get("error")]
        ref_rows = [r for r in m_rows if r.get("has_reference")]
        qmsum_rows = [r for r in m_rows if not r.get("has_reference")]

        def avg(subset: list[dict[str, Any]], field: str) -> float | None:
            vals = [r[field] for r in subset if r.get(field) is not None]
            return round(statistics.mean(vals), 2) if vals else None

        by_group: dict[str, float | None] = {}
        for tg in active_groups:
            tg_rows = [r for r in m_rows if r["task_group"] == tg]
            by_group[f"overall_{tg}"] = avg(tg_rows, "overall")

        perf = perf_by_model.get(model, {})
        summary.append({
            "model": model,
            "judge_model": judge_model,
            "judged_ok": len(m_rows),
            "judged_err": len(err_rows),
            "ref_n": len(ref_rows),
            "ref_overall_avg": avg(ref_rows, "overall"),
            "ref_correctness_avg": avg(ref_rows, "correctness"),
            "ref_completeness_avg": avg(ref_rows, "completeness"),
            "ref_faithfulness_avg": avg(ref_rows, "faithfulness"),
            "ref_pass_rate_pct": round(100.0 * sum(1 for r in ref_rows if r.get("pass_strict")) / len(ref_rows), 1)
            if ref_rows
            else None,
            **by_group,
            "qmsum_noref_avg": avg(qmsum_rows, "overall"),
            "median_ttft_ms": perf.get("median_ttft_ms"),
            "median_ttfa_ms": perf.get("median_ttfa_ms"),
            "median_total_ms": perf.get("median_total_ms"),
            "median_tok_per_s": perf.get("median_tok_per_s"),
            "avg_reasoning_tokens": perf.get("avg_reasoning_tokens"),
            "avg_completion_tokens": perf.get("avg_completion_tokens"),
            "max_vram_mb": perf.get("max_vram_mb"),
        })

    out_json = results_dir / "judge_deepseek_v4.1_summary.json"
    out_csv = results_dir / "judge_deepseek_v4.1_summary.csv"
    out_json.write_text(json.dumps(summary, indent=2, ensure_ascii=False), encoding="utf-8")
    if summary:
        with out_csv.open("w", newline="", encoding="utf-8") as fh:
            writer = csv.DictWriter(fh, fieldnames=list(summary[0].keys()))
            writer.writeheader()
            writer.writerows(summary)
    print(f"Summary geschrieben: {out_json}", flush=True)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--results-dir",
        type=Path,
        default=Path("/Users/leostrietzel/Projekte/Grafiken/Uni/Forschungsmethoden/projekt/benchmark/results/pilot_t4"),
    )
    parser.add_argument("--judge-model", type=str, default=DEFAULT_MODEL)
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument("--max-retries", type=int, default=6)
    parser.add_argument("--request-delay", type=float, default=0.0)
    parser.add_argument("--dry-run", action="store_true")
    args = parser.parse_args()

    items = load_pilot_items(args.results_dir)
    out_jsonl = args.results_dir / "judge_deepseek_v4.1.jsonl"

    done_keys: set[tuple[str, str]] = set()
    if out_jsonl.exists():
        for line in out_jsonl.read_text(encoding="utf-8").splitlines():
            if line.strip():
                rec = json.loads(line)
                if not rec.get("error"):
                    done_keys.add((rec["model"], rec["task_id"]))

    pending = [r for r in items if (r["model"], r["task_id"]) not in done_keys]

    if args.dry_run:
        print(json.dumps({
            "judge_model": args.judge_model,
            "total_items": len(items),
            "already_done": len(done_keys),
            "pending": len(pending),
            "out_jsonl": str(out_jsonl),
        }, indent=2))
        return

    env_path = Path(__file__).resolve().parents[1] / ".env"
    load_dotenv(env_path)
    api_key = os.getenv("SAIA_API_KEY")
    base_url = os.getenv("SAIA_BASE_URL", "https://chat-ai.academiccloud.de/v1")
    if not api_key:
        raise RuntimeError("SAIA_API_KEY fehlt in .env")

    client = OpenAI(api_key=api_key, base_url=base_url, timeout=90.0, max_retries=0)
    print(f"Starte SAIA Judge ({args.judge_model}): {len(pending)} offen / {len(items)} gesamt (workers={args.workers})", flush=True)

    completed = 0
    consecutive_errors = 0
    stop_event = threading.Event()
    with out_jsonl.open("a", encoding="utf-8") as fh:
        with ThreadPoolExecutor(max_workers=args.workers) as pool:
            futs = [
                pool.submit(judge_one, client, args.judge_model, rec, args.max_retries, args.request_delay, stop_event)
                for rec in pending
            ]
            for fut in as_completed(futs):
                res = fut.result()
                if res is None:
                    continue
                fh.write(json.dumps(res, ensure_ascii=False) + "\n")
                fh.flush()
                completed += 1
                if res.get("error"):
                    consecutive_errors += 1
                    if consecutive_errors >= 3:
                        stop_event.set()
                        for pending_fut in futs:
                            pending_fut.cancel()
                        print("Abbruch Judge nach 3 aufeinanderfolgenden Fehlern (Checkpoint gespeichert).", flush=True)
                else:
                    consecutive_errors = 0
                if completed % 25 == 0 or completed == len(pending) or res.get("error"):
                    print(
                        f"  [{completed}/{len(pending)}] {res['model']} | {res['task_group']} | "
                        f"overall={res['overall']} corr={res['correctness']} err={res['error']}",
                        flush=True,
                    )

    summarize(args.results_dir, out_jsonl, args.judge_model)
    if stop_event.is_set():
        raise SystemExit(2)


if __name__ == "__main__":
    main()
