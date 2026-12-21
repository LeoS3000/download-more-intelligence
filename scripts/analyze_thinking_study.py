"""Statistische Paar-Analyse: Thinking vs. Non-Thinking (High Token Budget auf T4).

Vergleicht zu jedem Modell den Direct- und Thinking-Arm auf exakt denselben
Task-IDs (qualitativ anhand SAIA-Judge-Scores und quantitativ anhand Latenz,
TTFA, Token-Budget, Durchsatz und DE-vs.-EN-Kontrast).
"""

from __future__ import annotations

import argparse
import csv
import json
import math
import statistics
from pathlib import Path
from typing import Any


def _exact_two_sided_sign_p(wins: int, losses: int) -> float | None:
    """Exakter zweiseitiger Vorzeichentest (Binomial p=0.5 über nicht-unentschiedene Paare)."""
    n = wins + losses
    if n == 0:
        return None
    k = min(wins, losses)
    tail = sum(math.comb(n, i) for i in range(0, k + 1)) * (0.5 ** n)
    return round(min(1.0, 2.0 * tail), 4)


def _read_jsonl(path: Path) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    if not path.exists():
        return rows
    for line in path.read_text(encoding="utf-8").splitlines():
        if line.strip():
            try:
                rows.append(json.loads(line))
            except json.JSONDecodeError:
                pass
    return rows


def _base_model_name(model_key: str) -> tuple[str, str | None]:
    for suffix, arm in (
        ("_direct", "direct"),
        ("_think", "think"),
        ("_t3_direct", "direct"),
        ("_t3_think", "think"),
    ):
        if model_key.endswith(suffix):
            return model_key[: -len(suffix)], arm
    return model_key, None


def analyze_directory(results_dir: Path) -> dict[str, Any]:
    raw_by_model: dict[str, dict[str, dict[str, Any]]] = {}
    for jp in sorted(results_dir.glob("*.jsonl")):
        if jp.name.startswith("judge_") or jp.name == "judgements.jsonl":
            continue
        for rec in _read_jsonl(jp):
            m = rec.get("model") or jp.stem
            tid = rec.get("task_id")
            if tid:
                raw_by_model.setdefault(m, {})[tid] = rec

    judge_path = results_dir / "judge_deepseek_v4.1.jsonl"
    judge_by_model: dict[str, dict[str, dict[str, Any]]] = {}
    for rec in _read_jsonl(judge_path):
        m = rec.get("model")
        tid = rec.get("task_id")
        if m and tid and not rec.get("error"):
            judge_by_model.setdefault(m, {})[tid] = rec

    grouped: dict[str, dict[str, str]] = {}
    for m in sorted(set(raw_by_model) | set(judge_by_model)):
        base, arm = _base_model_name(m)
        if arm:
            grouped.setdefault(base, {})[arm] = m

    arm_rows: list[dict[str, Any]] = []
    paired_rows: list[dict[str, Any]] = []

    for m in sorted(set(raw_by_model)):
        recs = [r for r in raw_by_model[m].values() if not r.get("error")]
        jmap = judge_by_model.get(m, {})
        j_ok = [jmap[tid] for tid in raw_by_model[m] if tid in jmap]
        j_ref = [j for j in j_ok if j.get("has_reference")]
        j_de = [j for j in j_ref if j.get("language") == "DE"]
        j_en = [j for j in j_ref if j.get("language") == "EN"]

        def avg_j(sub: list[dict[str, Any]], key: str) -> float | None:
            vals = [x[key] for x in sub if x.get(key) is not None]
            return round(statistics.mean(vals), 2) if vals else None

        ttfts = [r["ttft_ms"] for r in recs if r.get("ttft_ms") is not None]
        ttfas = [r["ttfa_ms"] for r in recs if r.get("ttfa_ms") is not None]
        totals = [r["total_latency_ms"] for r in recs if r.get("total_latency_ms") is not None]
        speeds = [r["decode_tokens_per_sec"] for r in recs if r.get("decode_tokens_per_sec") is not None]
        vrams = [r["peak_vram_mb"] for r in recs if r.get("peak_vram_mb") is not None]
        rtoks = [r.get("reasoning_tokens") if r.get("reasoning_tokens") is not None else 0 for r in recs]
        ctoks = [r.get("completion_tokens") or 0 for r in recs]

        base, arm = _base_model_name(m)
        arm_rows.append({
            "model": m,
            "base_model": base,
            "arm": arm or "direct",
            "n_ok": len(recs),
            "n_empty_resp": sum(1 for r in recs if not (r.get("response_text") or "").strip()),
            "n_finish_length": sum(1 for r in recs if r.get("finish_reason") == "length"),
            "ref_n": len(j_ref),
            "ref_overall": avg_j(j_ref, "overall"),
            "ref_correctness": avg_j(j_ref, "correctness"),
            "ref_completeness": avg_j(j_ref, "completeness"),
            "ref_faithfulness": avg_j(j_ref, "faithfulness"),
            "ref_pass_pct": round(100.0 * sum(1 for x in j_ref if x.get("pass_strict")) / len(j_ref), 1)
            if j_ref
            else None,
            "de_ref_overall": avg_j(j_de, "overall"),
            "en_ref_overall": avg_j(j_en, "overall"),
            "median_ttft_ms": round(statistics.median(ttfts), 1) if ttfts else None,
            "median_ttfa_ms": round(statistics.median(ttfas), 1) if ttfas else None,
            "median_total_ms": round(statistics.median(totals), 1) if totals else None,
            "median_tok_per_s": round(statistics.median(speeds), 2) if speeds else None,
            "avg_reasoning_tok": round(statistics.mean(rtoks), 1) if rtoks else None,
            "avg_completion_tok": round(statistics.mean(ctoks), 1) if ctoks else None,
            "max_vram_mb": max(vrams) if vrams else None,
        })

    for base, arms in sorted(grouped.items()):
        if "direct" not in arms or "think" not in arms:
            continue
        dm, tm = arms["direct"], arms["think"]
        jd, jt = judge_by_model.get(dm, {}), judge_by_model.get(tm, {})
        rd, rt = raw_by_model.get(dm, {}), raw_by_model.get(tm, {})
        common_all = sorted(set(jd) & set(jt))
        common_ref = [
            tid for tid in common_all
            if jd[tid].get("has_reference") and jt[tid].get("has_reference")
        ]
        wins = losses = ties = 0
        pass_direct = pass_think = 0
        deltas: list[float] = []
        corr_deltas: list[float] = []
        de_deltas: list[float] = []
        en_deltas: list[float] = []
        by_task_deltas: dict[str, list[float]] = {}
        for tid in common_all:
            od = jd[tid]["overall"]
            ot = jt[tid]["overall"]
            tg = jd[tid]["task_group"]
            if od is not None and ot is not None:
                by_task_deltas.setdefault(tg, []).append(ot - od)
        for tid in common_ref:
            od = jd[tid]["overall"]
            ot = jt[tid]["overall"]
            cd = jd[tid]["correctness"]
            ct = jt[tid]["correctness"]
            if od is not None and ot is not None:
                d = ot - od
                deltas.append(d)
                if jd[tid].get("language") == "DE":
                    de_deltas.append(d)
                else:
                    en_deltas.append(d)
                if d > 0:
                    wins += 1
                elif d < 0:
                    losses += 1
                else:
                    ties += 1
            if cd is not None and ct is not None:
                corr_deltas.append(ct - cd)
            if jd[tid].get("pass_strict"):
                pass_direct += 1
            if jt[tid].get("pass_strict"):
                pass_think += 1

        d_tot = [r["total_latency_ms"] for r in rd.values() if not r.get("error") and r.get("total_latency_ms")]
        t_tot = [r["total_latency_ms"] for r in rt.values() if not r.get("error") and r.get("total_latency_ms")]
        med_d_s = round(statistics.median(d_tot) / 1000.0, 2) if d_tot else None
        med_t_s = round(statistics.median(t_tot) / 1000.0, 2) if t_tot else None
        latency_x = round(med_t_s / med_d_s, 2) if (med_d_s and med_t_s) else None

        task_avgs = {
            f"delta_{tg}": round(statistics.mean(vals), 2)
            for tg, vals in sorted(by_task_deltas.items())
        }
        paired_rows.append({
            "base_model": base,
            "paired_ref_n": len(common_ref),
            "delta_overall": round(statistics.mean(deltas), 2) if deltas else None,
            "delta_correctness": round(statistics.mean(corr_deltas), 2) if corr_deltas else None,
            "delta_de": round(statistics.mean(de_deltas), 2) if de_deltas else None,
            "delta_en": round(statistics.mean(en_deltas), 2) if en_deltas else None,
            "pass_direct_pct": round(100.0 * pass_direct / len(common_ref), 1) if common_ref else None,
            "pass_think_pct": round(100.0 * pass_think / len(common_ref), 1) if common_ref else None,
            "delta_pass_pct": round(100.0 * (pass_think - pass_direct) / len(common_ref), 1) if common_ref else None,
            "think_wins": wins,
            "think_losses": losses,
            "ties": ties,
            "sign_test_p": _exact_two_sided_sign_p(wins, losses),
            "median_direct_s": med_d_s,
            "median_think_s": med_t_s,
            "latency_factor_x": latency_x,
            **task_avgs,
        })

    return {"arms": arm_rows, "paired": paired_rows}


def write_outputs(results_dir: Path, data: dict[str, Any]) -> None:
    (results_dir / "thinking_vs_direct_analysis.json").write_text(
        json.dumps(data, indent=2, ensure_ascii=False), encoding="utf-8"
    )
    if data["arms"]:
        with (results_dir / "thinking_vs_direct_arms.csv").open("w", newline="", encoding="utf-8") as fh:
            w = csv.DictWriter(fh, fieldnames=list(data["arms"][0].keys()))
            w.writeheader()
            w.writerows(data["arms"])
    if data["paired"]:
        all_keys: list[str] = []
        for r in data["paired"]:
            for k in r.keys():
                if k not in all_keys:
                    all_keys.append(k)
        with (results_dir / "thinking_vs_direct_paired.csv").open("w", newline="", encoding="utf-8") as fh:
            w = csv.DictWriter(fh, fieldnames=all_keys)
            w.writeheader()
            w.writerows(data["paired"])

    lines = ["# Thinking vs. Non-Thinking (High Token Budget, Tesla T4)", ""]
    if data["arms"]:
        lines.append("## 1. Arm-Übersicht (Hardware & Qualität)")
        lines.append("")
        lines.append("| Modell-Arm | N | Empty | Ref-Overall | Pass% | DE | EN | TTFA Med (ms) | Total Med (ms) | tok/s | Avg R-Tok | VRAM (MB) |")
        lines.append("| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |")
        for r in data["arms"]:
            lines.append(
                f"| `{r['model']}` | {r['n_ok']} | {r['n_empty_resp']} | "
                f"{r['ref_overall']} | {r['ref_pass_pct']} | {r['de_ref_overall']} | {r['en_ref_overall']} | "
                f"{r['median_ttfa_ms']} | {r['median_total_ms']} | {r['median_tok_per_s']} | "
                f"{r['avg_reasoning_tok']} | {r['max_vram_mb']} |"
            )
        lines.append("")
    if data["paired"]:
        lines.append("## 2. Paarweiser Effekt (Thinking − Direct auf identischen Gold-Ref-Aufgaben)")
        lines.append("")
        lines.append("| Modell | Paar-N | Δ Overall | Δ Corr | Direct Pass% | Think Pass% | Δ Pass% | W/L/T | Sign-Test p | Faktor Zeit |")
        lines.append("| :--- | ---: | ---: | ---: | ---: | ---: | ---: | :---: | ---: | ---: |")
        for p in data["paired"]:
            wlt = f"{p['think_wins']}/{p['think_losses']}/{p['ties']}"
            lines.append(
                f"| `{p['base_model']}` | {p['paired_ref_n']} | {p['delta_overall']} | {p['delta_correctness']} | "
                f"{p['pass_direct_pct']} | {p['pass_think_pct']} | {p['delta_pass_pct']} | "
                f"{wlt} | {p['sign_test_p']} | {p['latency_factor_x']}x |"
            )
        lines.append("")
        lines.append("## 3. Aufgaben- & Sprach-Deltas (Thinking − Direct Overall)")
        lines.append("")
        lines.append("| Modell | Δ DE | Δ EN | Δ cuad | Δ finqa | Δ tatqa | Δ germandpr | Δ avemio_hard | Δ qmsum (No-Ref) |")
        lines.append("| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |")
        for p in data["paired"]:
            lines.append(
                f"| `{p['base_model']}` | {p.get('delta_de')} | {p.get('delta_en')} | "
                f"{p.get('delta_cuad')} | {p.get('delta_finqa')} | {p.get('delta_tatqa')} | "
                f"{p.get('delta_germandpr')} | {p.get('delta_avemio_hard')} | {p.get('delta_qmsum')} |"
            )
    (results_dir / "thinking_vs_direct_analysis.md").write_text("\n".join(lines) + "\n", encoding="utf-8")


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--results-dir",
        type=Path,
        default=Path("/Users/leostrietzel/Projekte/Grafiken/Uni/Forschungsmethoden/projekt/benchmark/results/pilot_t4_thinking_budget"),
    )
    args = parser.parse_args()
    data = analyze_directory(args.results_dir)
    write_outputs(args.results_dir, data)
    print((args.results_dir / "thinking_vs_direct_analysis.md").read_text(encoding="utf-8"))


if __name__ == "__main__":
    main()
