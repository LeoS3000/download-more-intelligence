"""Führt die Codex-CLI-Frontier-Referenz (z. B. gpt-6.2-sol, reasoning_effort=medium)
automatisiert ohne Tool-Nutzung über die exakten n=60 Aufgaben aus und bewertet
anschließend optional mit deepseek-v4.1-flash-1017 über SAIA.

Hinweis zur Methodik: Codex CLI erzeugt einen eigenen Agenten-Systemprompt und
streamt keine Token-für-Token-TTFT-Chunks. Daher werden TTFT/TTFA/Tokens-pro-Sekunde
bewusst auf None gesetzt und ausschließlich die Antwortqualität (Information Quality)
ausgewertet (die CLI-Gesamtdauer wird informell als cli_wall_ms gespeichert).
"""

from __future__ import annotations

import argparse
import json
import random
import subprocess
import sys
import tempfile
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

SCRIPTS_DIR = Path(__file__).resolve().parent
sys.path.insert(0, str(SCRIPTS_DIR))
from run_benchmark import BenchmarkItem, load_task_items

TASKS = ("cuad", "qmsum", "finqa", "tatqa", "germandpr", "avemio_hard")


def run_single_codex_item(
    item: BenchmarkItem,
    model: str,
    effort: str,
    timeout_s: float,
    empty_cwd: Path,
) -> dict[str, Any]:
    prompt = (
        "Answer strictly based on the role instruction and task below. "
        "Do NOT call any tools, do NOT inspect files, and do NOT run shell commands. "
        "Output only the direct answer.\n\n"
        f"[System Role]\n{item.system_prompt}\n\n"
        f"[Task]\n{item.user_prompt}"
    )

    with tempfile.NamedTemporaryFile(suffix=".txt", delete=False) as tf:
        out_txt = Path(tf.name)

    t0 = time.perf_counter()
    err_msg: str | None = None
    response_text = ""
    input_tokens: int | None = None
    output_tokens: int | None = None
    reasoning_tokens: int | None = None

    try:
        cmd = [
            "codex",
            "exec",
            "-m", model,
            "-c", f'model_reasoning_effort="{effort}"',
            "-s", "read-only",
            "--ephemeral",
            "--skip-git-repo-check",
            "-C", str(empty_cwd),
            "-o", str(out_txt),
            "--json",
            "-",
        ]
        proc = subprocess.run(
            cmd,
            input=prompt,
            text=True,
            capture_output=True,
            timeout=timeout_s,
            check=False,
        )
        for line in proc.stdout.splitlines():
            line = line.strip()
            if not line.startswith("{"):
                continue
            try:
                ev = json.loads(line)
            except json.JSONDecodeError:
                continue
            if ev.get("type") == "turn.completed":
                usage = ev.get("usage") or {}
                input_tokens = usage.get("input_tokens")
                output_tokens = usage.get("output_tokens")
                reasoning_tokens = usage.get("reasoning_output_tokens")
            elif ev.get("type") == "error":
                err_msg = str(ev.get("message") or ev)
            elif ev.get("type") == "turn.failed":
                err_msg = str((ev.get("error") or {}).get("message") or ev)

        if out_txt.exists():
            response_text = out_txt.read_text(encoding="utf-8", errors="replace").strip()

        if proc.returncode != 0 and not err_msg:
            tail = (proc.stderr or proc.stdout or "").strip()[-300:]
            err_msg = f"codex rc={proc.returncode}: {tail}"
        elif not response_text and not err_msg:
            err_msg = "Leere Antwort von codex exec"
    except subprocess.TimeoutExpired:
        err_msg = f"Timeout nach {timeout_s}s"
    except Exception as exc:
        err_msg = f"{type(exc).__name__}: {exc}"
    finally:
        out_txt.unlink(missing_ok=True)

    elapsed_ms = round((time.perf_counter() - t0) * 1000.0, 1)
    return {
        "timestamp": datetime.now(timezone.utc).isoformat(),
        "task_id": item.task_id,
        "task_group": item.task_group,
        "language": item.language,
        "model": f"{model}_{effort}",
        "api_model": model,
        "reasoning_effort": effort,
        "backend": "codex-cli",
        "ttft_ms": None,
        "ttfa_ms": None,
        "total_latency_ms": None,
        "cli_wall_ms": elapsed_ms,
        "decode_tokens_per_sec": None,
        "e2e_tokens_per_sec": None,
        "prompt_tokens": input_tokens,
        "completion_tokens": output_tokens,
        "reasoning_tokens": reasoning_tokens or 0,
        "response_chars": len(response_text),
        "peak_vram_mb": None,
        "response_text": response_text,
        "reasoning_text": "",
        "reference_answer": item.reference_answer,
        "error": err_msg,
    }


def main() -> None:
    bench_root = Path(__file__).resolve().parents[1]
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", type=str, default="gpt-6.2-sol")
    parser.add_argument("--effort", type=str, default="medium")
    parser.add_argument("--data-dir", type=Path, default=bench_root / "data/pilot_local")
    parser.add_argument("--out-dir", type=Path, default=bench_root / "results/frontier_codex_60")
    parser.add_argument("--n-per-task", type=int, default=10)
    parser.add_argument("--max-context-chars", type=int, default=14000)
    parser.add_argument("--timeout", type=float, default=180.0)
    parser.add_argument("--request-delay", type=float, default=1.5)
    parser.add_argument("--max-retries", type=int, default=4)
    parser.add_argument("--max-consecutive-errors", type=int, default=3)
    parser.add_argument("--judge-model", type=str, default="deepseek-v4.1-flash-1017")
    parser.add_argument("--judge-workers", type=int, default=2)
    parser.add_argument("--judge-delay", type=float, default=1.2)
    parser.add_argument("--skip-judge", action="store_true")
    parser.add_argument("--dry-run", action="store_true")
    args = parser.parse_args()

    items = load_task_items(
        data_dir=args.data_dir,
        tasks=list(TASKS),
        n_per_task=args.n_per_task,
        seed=42,
        max_context_chars=args.max_context_chars,
    )
    run_name = f"{args.model}_{args.effort}"
    out_file = args.out_dir / f"{run_name}.jsonl"

    if args.dry_run:
        print(json.dumps({
            "model": args.model,
            "reasoning_effort": args.effort,
            "run_name": run_name,
            "items_count": len(items),
            "first_task_id": items[0].task_id if items else None,
            "last_task_id": items[-1].task_id if items else None,
            "out_file": str(out_file),
            "judge_model": None if args.skip_judge else args.judge_model,
        }, indent=2, ensure_ascii=False))
        return

    args.out_dir.mkdir(parents=True, exist_ok=True)
    done_ids: set[str] = set()
    if out_file.exists():
        for line in out_file.read_text(encoding="utf-8").splitlines():
            if line.strip():
                try:
                    rec = json.loads(line)
                    if rec.get("task_id") and not rec.get("error"):
                        done_ids.add(rec["task_id"])
                except json.JSONDecodeError:
                    pass

    print(f"Starte Codex {run_name}: {len(items)} Aufgaben ({len(done_ids)} bereits fertig) -> {out_file}", flush=True)
    consecutive_errors = 0
    with tempfile.TemporaryDirectory(prefix="codex_empty_") as tmp_cwd:
        empty_cwd = Path(tmp_cwd)
        with out_file.open("a", encoding="utf-8") as fh:
            for idx, item in enumerate(items, start=1):
                if item.task_id in done_ids:
                    continue
                res: dict[str, Any] | None = None
                for attempt in range(args.max_retries + 1):
                    res = run_single_codex_item(
                        item=item,
                        model=args.model,
                        effort=args.effort,
                        timeout_s=args.timeout,
                        empty_cwd=empty_cwd,
                    )
                    err = res.get("error")
                    if not err or attempt >= args.max_retries:
                        break
                    err_low = err.lower()
                    is_daily = "usage limit" in err_low and "day" in err_low
                    if is_daily:
                        break
                    wait_s = min(90.0, 5.0 * (2 ** attempt)) + random.uniform(0.5, 2.0)
                    print(
                        f"  [{idx}/{len(items)}] {item.task_id}: Retry {attempt + 1}/{args.max_retries} in {wait_s:.1f}s wegen: {err[:120]}",
                        flush=True,
                    )
                    time.sleep(wait_s)

                assert res is not None
                fh.write(json.dumps(res, ensure_ascii=False) + "\n")
                fh.flush()
                print(
                    f"  [{idx}/{len(items)}] {item.task_id}: Wall={res['cli_wall_ms']}ms | "
                    f"Chars={res['response_chars']} | Err={res['error']}",
                    flush=True,
                )
                if res.get("error"):
                    consecutive_errors += 1
                    if consecutive_errors >= args.max_consecutive_errors:
                        print(
                            f"Abbruch nach {consecutive_errors} aufeinanderfolgenden Fehlern (Checkpoint bleibt erhalten).",
                            flush=True,
                        )
                        raise SystemExit(2)
                else:
                    consecutive_errors = 0
                if args.request_delay > 0 and idx < len(items):
                    time.sleep(args.request_delay)

    if not args.skip_judge:
        print(f"\n=== SAIA Judge ({args.judge_model}) für Codex ===", flush=True)
        judge_script = SCRIPTS_DIR / "judge_pilot_saia.py"
        jcmd = [
            sys.executable,
            str(judge_script),
            "--results-dir", str(args.out_dir),
            "--judge-model", args.judge_model,
            "--workers", str(args.judge_workers),
            "--max-retries", "6",
            "--request-delay", str(args.judge_delay),
        ]
        jres = subprocess.run(jcmd, check=False)
        if jres.returncode != 0:
            raise SystemExit(jres.returncode)

    print("\n=== FRONTIER_CODEX_60_DONE ===", flush=True)


if __name__ == "__main__":
    main()
