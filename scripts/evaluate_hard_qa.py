"""Auswertung für hard_qa_v1:
- Deterministische exakte MCQ-Accuracy (LongBench-v2, MMLU-Pro) — 0 Judge-Kosten!
- Integration von SAIA-Judge JSONL (judge_deepseek_v4.1.jsonl) für offene QA-Aufgaben
- Kompakte CSV- & Markdown-Berichte für Phase A (Engine-Battle), Phase B & Lane 2
"""

from __future__ import annotations

import argparse
import csv
import json
import re
import statistics
from pathlib import Path
from typing import Any


def extract_mcq_label(text: str, valid_labels: set[str] | None = None) -> str | None:
    """Extrahiert deterministisch den gewählten Buchstaben aus einer MCQ-Modellantwort."""
    if not text:
        return None
    allowed = {c.upper() for c in valid_labels} if valid_labels else set("ABCDEFGHIJ")
    patterns = [
        r"(?i)\bANSWER\s*:\s*\(?([A-J])\)?\b",
        r"(?i)\b(?:final\s+answer|correct\s+answer|antwort)\s*(?:is|ist|:)\s*\(?([A-J])\)?\b",
        r"^\s*\(?([A-J])\)?\s*(?:[\.\):]|$)",
    ]
    for pat in patterns:
        matches = re.findall(pat, text.strip(), flags=re.MULTILINE)
        if matches:
            cand = matches[-1].upper()
            if cand in allowed:
                return cand
    # Fallback: letzter alleinstehender Buchstabe in Klammern oder am Zeilenende
    tail_matches = re.findall(r"\b([A-J])\b", text[-80:])
    for cand in reversed(tail_matches):
        if cand.upper() in allowed:
            return cand.upper()
    return None


def score_mcq_records(records: list[dict[str, Any]]) -> dict[str, Any]:
    """Wertet alle mcq_exact Einträge deterministisch aus."""
    mcq_rows = [r for r in records if r.get("eval_type") == "mcq_exact" and not r.get("error")]
    if not mcq_rows:
        return {"mcq_n": 0, "mcq_acc_pct": None, "mcq_by_group": {}}
    by_group: dict[str, list[bool]] = {}
    all_hits: list[bool] = []
    for r in mcq_rows:
        choices = r.get("choices") or {}
        valid = set(choices.keys()) if isinstance(choices, dict) and choices else set("ABCDEFGHIJ")
        pred = extract_mcq_label(r.get("response_text", ""), valid)
        gold = str(r.get("gold_label", "")).strip().upper()
        hit = bool(pred and gold and pred == gold)
        all_hits.append(hit)
        by_group.setdefault(r.get("task_group", "mcq"), []).append(hit)
    return {
        "mcq_n": len(all_hits),
        "mcq_acc_pct": round(100.0 * sum(all_hits) / len(all_hits), 1),
        "mcq_by_group": {g: round(100.0 * sum(v) / len(v), 1) for g, v in sorted(by_group.items())},
    }


def evaluate_results_dir(results_dir: Path, judge_jsonl: Path | None = None) -> list[dict[str, Any]]:
    """Aggregiert alle Run-JSONLs inkl. MCQ-Accuracy, Latency/VRAM/RAM/SSD und optionalem Judge."""
    judge_map: dict[tuple[str, str], dict[str, Any]] = {}
    jp = judge_jsonl or (results_dir / "judge_deepseek_v4.1.jsonl")
    if jp.exists():
        for line in jp.read_text(encoding="utf-8").splitlines():
            if not line.strip():
                continue
            try:
                rec = json.loads(line)
                if not rec.get("error"):
                    judge_map[(rec.get("model", ""), rec.get("task_id", ""))] = rec
            except json.JSONDecodeError:
                pass

    rows: list[dict[str, Any]] = []
    for path in sorted(results_dir.glob("*.jsonl")):
        if path.name.startswith("judge_"):
            continue
        recs = []
        for line in path.read_text(encoding="utf-8").splitlines():
            if line.strip():
                try:
                    recs.append(json.loads(line))
                except json.JSONDecodeError:
                    pass
        if not recs:
            continue
        ok = [r for r in recs if not r.get("error")]
        run_key = ok[0].get("model", path.stem) if ok else path.stem
        mcq = score_mcq_records(ok)

        judge_scores = [
            judge_map[(run_key, r["task_id"])]
            for r in ok
            if (run_key, r["task_id"]) in judge_map
        ]
        overall_vals = [j["overall"] for j in judge_scores if j.get("overall") is not None]
        pass_vals = [1 for j in judge_scores if j.get("pass_strict")]

        def med(field: str) -> float | None:
            vals = [r[field] for r in ok if r.get(field) is not None]
            return round(float(statistics.median(vals)), 1) if vals else None

        def mx(field: str) -> float | None:
            vals = [r[field] for r in ok if r.get(field) is not None]
            return round(float(max(vals)), 1) if vals else None

        ssd_vals = [r["ssd_read_bytes_delta"] for r in ok if r.get("ssd_read_bytes_delta") is not None]
        turns_vals = [r["turns"] for r in ok if r.get("turns") is not None]
        tool_err_vals = [r["tool_errors"] for r in ok if r.get("tool_errors") is not None]

        rows.append(
            {
                "run_key": run_key,
                "engine": ok[0].get("engine", "") if ok else "",
                "lane": ok[0].get("lane", "") if ok else "",
                "n_ok": len(ok),
                "n_err": len(recs) - len(ok),
                "mcq_n": mcq["mcq_n"],
                "mcq_acc_pct": mcq["mcq_acc_pct"],
                "judge_n": len(judge_scores),
                "judge_overall_avg": round(statistics.mean(overall_vals), 2) if overall_vals else None,
                "judge_pass_pct": round(100.0 * len(pass_vals) / len(judge_scores), 1) if judge_scores else None,
                "median_ttft_ms": med("ttft_ms"),
                "median_ttfa_ms": med("ttfa_ms"),
                "median_total_ms": med("total_latency_ms"),
                "median_tok_per_s": med("decode_tokens_per_sec"),
                "max_vram_mb": mx("peak_vram_mb"),
                "max_rss_hwm_mb": mx("proc_hwm_mb"),
                "ssd_read_mb_total": round(sum(ssd_vals) / (1024 * 1024), 1) if ssd_vals else None,
                "avg_turns": round(statistics.mean(turns_vals), 2) if turns_vals else None,
                "tool_errors_total": sum(tool_err_vals) if tool_err_vals else None,
            }
        )

    out_json = results_dir / "hard_qa_summary.json"
    out_csv = results_dir / "hard_qa_summary.csv"
    out_md = results_dir / "hard_qa_summary.md"
    out_json.write_text(json.dumps(rows, indent=2, ensure_ascii=False), encoding="utf-8")
    if rows:
        with out_csv.open("w", newline="", encoding="utf-8") as fh:
            w = csv.DictWriter(fh, fieldnames=list(rows[0].keys()))
            w.writeheader()
            w.writerows(rows)
        headers = ["run_key", "engine", "lane", "n_ok", "mcq_acc_pct", "judge_overall_avg", "median_ttft_ms", "median_total_ms", "median_tok_per_s", "max_vram_mb", "max_rss_hwm_mb"]
        md_lines = [
            "| " + " | ".join(headers) + " |",
            "| " + " | ".join(["---"] * len(headers)) + " |",
        ]
        for r in rows:
            md_lines.append("| " + " | ".join("" if r.get(h) is None else str(r.get(h)) for h in headers) + " |")
        out_md.write_text("\n".join(md_lines) + "\n", encoding="utf-8")
    return rows


def main() -> None:
    p = argparse.ArgumentParser(description="Wertet hard_qa_v1 Ergebnisse (MCQ + Judge + Hardware-Tax) aus.")
    p.add_argument("--results-dir", type=Path, required=True)
    p.add_argument("--judge-jsonl", type=Path, default=None)
    args = p.parse_args()
    rows = evaluate_results_dir(args.results_dir, args.judge_jsonl)
    print(json.dumps(rows, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
