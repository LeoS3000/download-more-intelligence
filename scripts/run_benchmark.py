"""Einheitlicher Pilot- & Haupt-Benchmark-Runner für lokale LLM-Server (llama-server / Ollama)
und serverseitige GWDG-SAIA-Baselines.

Misst per Streaming exakt: TTFT (ms), Gesamtantwortzeit (ms), Decode-Tokens/s,
Prompt-/Completion-Tokens, Peak-VRAM (via nvidia-smi) und schreibt jede Aufgabe
sofort als Checkpoint-Zeile in eine JSONL-Datei.
"""

from __future__ import annotations

import argparse
import ast
import json
import os
import random
import re
import shutil
import subprocess
import sys
import time
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import pandas as pd


@dataclass(frozen=True)
class BenchmarkItem:
    """Einzelne standardisierte Benchmark-Aufgabe."""

    task_id: str
    task_group: str
    language: str
    system_prompt: str
    user_prompt: str
    reference_answer: str
    eval_type: str = "judge_ref"
    choices: dict[str, str] | None = None
    gold_label: str = ""
    max_arch_ctx: int | None = None
    doc_ids: list[str] | None = None
    source: str = ""
    prompt_truncated: bool = False
    orig_prompt_chars: int = 0
    sent_prompt_chars: int = 0


SUPPORTED_TASKS: tuple[str, ...] = (
    "cuad",
    "qmsum",
    "finqa",
    "tatqa",
    "germandpr",
    "avemio_hard",
    "longbench_v2",
    "musique",
    "frames",
    "financebench",
    "mmlu_pro",
    "bgb_law_qa",
)


def read_linux_proc_telemetry(pid: int | None) -> dict[str, int | None]:
    """Liest Linux /proc/<pid> Telemetrie (VmRSS, VmHWM, read_bytes, ru_majflt) für RAM/SSD-Tax."""
    out: dict[str, int | None] = {
        "rss_mb": None,
        "hwm_mb": None,
        "io_read_bytes": None,
        "majflt": None,
    }
    if pid is None or pid <= 0:
        return out
    proc_dir = Path(f"/proc/{pid}")
    if not proc_dir.exists():
        return out
    try:
        status = (proc_dir / "status").read_text(encoding="utf-8", errors="ignore")
        for line in status.splitlines():
            if line.startswith("VmRSS:"):
                kb = int(line.split()[1])
                out["rss_mb"] = round(kb / 1024)
            elif line.startswith("VmHWM:"):
                kb = int(line.split()[1])
                out["hwm_mb"] = round(kb / 1024)
    except Exception:
        pass
    try:
        io_txt = (proc_dir / "io").read_text(encoding="utf-8", errors="ignore")
        for line in io_txt.splitlines():
            if line.startswith("read_bytes:"):
                out["io_read_bytes"] = int(line.split()[1])
    except Exception:
        pass
    try:
        stat_txt = (proc_dir / "stat").read_text(encoding="utf-8", errors="ignore")
        # Feld 12 (nach ')') ist majflt -> Index 9 im Rest-Array
        tail = stat_txt.rsplit(")", 1)[1].split()
        out["majflt"] = int(tail[9])
    except Exception:
        pass
    return out


def apply_context_policy(user_prompt: str, policy: str) -> tuple[str, bool, int, int]:
    """Wendet context_policy ('full' | 'cap:<chars>' | 'arch_limit') auf einen Prompt an."""
    orig = len(user_prompt)
    pol = (policy or "full").strip().lower()
    if pol in ("full", "none", "arch_limit"):
        return user_prompt, False, orig, orig
    if pol.startswith("cap:"):
        cap = int(pol.split(":", 1)[1])
        if cap > 0 and orig > cap:
            cut = user_prompt[:cap] + "\n...[gekürzt]..."
            return cut, True, orig, len(cut)
    return user_prompt, False, orig, orig


def default_data_dir() -> Path:
    drive_path = Path("/content/drive/MyDrive/forschungsmethoden_datasets")
    if drive_path.exists():
        return drive_path
    return Path("data/drive_staging")


def load_env_safely(env_file: Path | None) -> None:
    try:
        from dotenv import load_dotenv
    except ImportError:
        return
    candidates: list[Path] = []
    if env_file is not None:
        candidates.append(env_file)
    candidates.extend([Path(".env"), Path("/tmp/.bench.env")])
    for path in candidates:
        if path.exists():
            load_dotenv(path, override=False)
            return


def _truncate(text: str, max_chars: int) -> str:
    if max_chars <= 0 or len(text) <= max_chars:
        return text
    return text[:max_chars] + "\n...[gekürzt]..."


def _truncate_qmsum_keep_query(text: str, max_chars: int) -> str:
    if max_chars <= 0 or len(text) <= max_chars:
        return text
    marker = "\n\nQuery:\n"
    if marker not in text:
        return _truncate(text, max_chars)
    transcript, query_tail = text.rsplit(marker, 1)
    preserved_tail = f"{marker}{query_tail}"
    budget = max(200, max_chars - len(preserved_tail) - 24)
    return transcript[:budget] + "\n...[gekürzt]..." + preserved_tail


def _normalize_text(val: Any) -> str:
    if val is None:
        return ""
    if isinstance(val, (list, tuple)):
        return "\n".join(_normalize_text(x) for x in val)
    if hasattr(val, "tolist"):
        return _normalize_text(val.tolist())
    return str(val).strip()


def _load_ragbench_items(
    df: pd.DataFrame,
    task_group: str,
    system_prompt: str,
    context_label: str,
    rng: random.Random,
    n_per_task: int,
    max_context_chars: int,
) -> list[BenchmarkItem]:
    """Lädt eine deterministisch gesampelte Teilmenge aus einem RAGBench-Parquet."""
    indices = list(range(len(df)))
    rng.shuffle(indices)
    loaded: list[BenchmarkItem] = []
    for idx in indices[:n_per_task]:
        row = df.iloc[idx]
        docs = _truncate(_normalize_text(row.get("documents")), max_context_chars)
        loaded.append(
            BenchmarkItem(
                task_id=f"{task_group}_{row.get('id', idx)}",
                task_group=task_group,
                language="EN",
                system_prompt=system_prompt,
                user_prompt=f"{context_label}:\n{docs}\n\nQuestion:\n{row.get('question', '')}",
                reference_answer=_normalize_text(row.get("response")),
            )
        )
    return loaded


def load_task_items(
    data_dir: Path,
    tasks: list[str],
    n_per_task: int,
    seed: int,
    max_context_chars: int,
) -> list[BenchmarkItem]:
    """Lädt eine deterministisch gesampelte Stichprobe aus den Parquet-Datasets."""
    rng = random.Random(seed)
    items: list[BenchmarkItem] = []

    for task in tasks:
        if task == "cuad":
            df = pd.read_parquet(data_dir / "cuad_ragbench" / "test.parquet")
            items.extend(
                _load_ragbench_items(
                    df=df,
                    task_group="cuad",
                    system_prompt=(
                        "You are a precise legal contract analyst. Answer solely based on the "
                        "provided contract excerpts. If the information is missing, state so explicitly."
                    ),
                    context_label="Contract excerpts",
                    rng=rng,
                    n_per_task=n_per_task,
                    max_context_chars=max_context_chars,
                )
            )

        elif task == "qmsum":
            df = pd.read_parquet(data_dir / "qmsum" / "test.parquet")
            indices = list(range(len(df)))
            rng.shuffle(indices)
            for idx in indices[:n_per_task]:
                row = df.iloc[idx]
                prompt_text = _truncate_qmsum_keep_query(_normalize_text(row.get("input")), max_context_chars)
                items.append(
                    BenchmarkItem(
                        task_id=f"qmsum_{row.get('id', idx)}",
                        task_group="qmsum",
                        language="EN",
                        system_prompt=(
                            "You are an executive assistant summarizing business and committee meeting "
                            "transcripts accurately and concisely based strictly on the provided transcript."
                        ),
                        user_prompt=prompt_text,
                        reference_answer=_normalize_text(row.get("output")),
                    )
                )

        elif task == "finqa":
            df = pd.read_parquet(data_dir / "ragbench_business" / "finqa_test.parquet")
            items.extend(
                _load_ragbench_items(
                    df=df,
                    task_group="finqa",
                    system_prompt=(
                        "You are a financial analyst. Answer the question precisely using only the "
                        "provided financial report excerpts and tables. Show brief reasoning and the final value."
                    ),
                    context_label="Financial excerpts",
                    rng=rng,
                    n_per_task=n_per_task,
                    max_context_chars=max_context_chars,
                )
            )

        elif task == "tatqa":
            df = pd.read_parquet(data_dir / "ragbench_business" / "tatqa_test.parquet")
            items.extend(
                _load_ragbench_items(
                    df=df,
                    task_group="tatqa",
                    system_prompt=(
                        "You are a financial analyst. Answer the question precisely using only the "
                        "provided financial report excerpts and tables. Show brief reasoning and the final value."
                    ),
                    context_label="Financial report excerpts and tables",
                    rng=rng,
                    n_per_task=n_per_task,
                    max_context_chars=max_context_chars,
                )
            )

        elif task == "germandpr":
            df = pd.read_parquet(data_dir / "germandpr" / "test.parquet")
            indices = list(range(len(df)))
            rng.shuffle(indices)
            for idx in indices[:n_per_task]:
                row = df.iloc[idx]
                pos = row.get("positive_ctxs") or {}
                neg = row.get("hard_negative_ctxs") or {}
                passages: list[str] = []
                if isinstance(pos, dict) and pos.get("text") is not None:
                    passages.extend(list(pos["text"])[:1])
                if isinstance(neg, dict) and neg.get("text") is not None:
                    passages.extend(list(neg["text"])[:3])
                rng.shuffle(passages)
                context = _truncate(
                    "\n\n".join(f"[Passage {i+1}]\n{p}" for i, p in enumerate(passages)),
                    max_context_chars,
                )
                ans = _normalize_text(row.get("answers"))
                items.append(
                    BenchmarkItem(
                        task_id=f"germandpr_{idx}",
                        task_group="germandpr",
                        language="DE",
                        system_prompt=(
                            "Du bist ein präziser Büro- und Recherche-Assistent. Beantworte die Frage "
                            "ausschließlich anhand der relevanten Passage(n). Ignoriere thematisch ähnliche "
                            "Störpassagen und antworte knapp auf Deutsch."
                        ),
                        user_prompt=f"Kontextpassagen:\n{context}\n\nFrage:\n{row.get('question', '')}",
                        reference_answer=ans,
                    )
                )

        elif task == "avemio_hard":
            df = pd.read_parquet(data_dir / "avemio_german_rag_hard" / "all.parquet")
            indices = list(range(len(df)))
            rng.shuffle(indices)
            for idx in indices[:n_per_task]:
                row = df.iloc[idx]
                sys_p = _normalize_text(row.get("System")) or (
                    "Du bist ein präziser deutschsprachiger Dokumenten-Assistent."
                )
                usr_p = _truncate(_normalize_text(row.get("Instruction")), max_context_chars)
                items.append(
                    BenchmarkItem(
                        task_id=f"avemio_hard_{idx}",
                        task_group="avemio_hard",
                        language="DE",
                        system_prompt=sys_p,
                        user_prompt=usr_p,
                        reference_answer=_normalize_text(row.get("Chosen")),
                    )
                )

    return items


def query_vram_used_mb() -> float | None:
    if not shutil.which("nvidia-smi"):
        return None
    res = subprocess.run(
        ["nvidia-smi", "--query-gpu=memory.used", "--format=csv,noheader,nounits"],
        capture_output=True,
        text=True,
        check=False,
    )
    if res.returncode != 0 or not res.stdout.strip():
        return None
    vals = [float(line.strip()) for line in res.stdout.strip().splitlines() if line.strip()]
    return max(vals) if vals else None


def count_tokens_fallback(text: str) -> int:
    try:
        import tiktoken

        enc = tiktoken.get_encoding("cl100k_base")
        return len(enc.encode(text))
    except Exception:
        return max(1, len(text.split()))


_INLINE_THINK_PATTERNS: tuple[tuple[str, str], ...] = (
    ("<|channel>thought", "<channel|>"),
    ("<think>", "</think>"),
    ("<|content_thinking|>", "<|end_message|>"),
)


def _split_inline_thinking(raw: str) -> tuple[bool, str, str]:
    """Trennt inline Reasoning-Blöcke (Gemma4/Qwen/Inkling), falls Server nicht selbst parst."""
    for open_tag, close_tag in _INLINE_THINK_PATTERNS:
        if open_tag not in raw:
            continue
        start = raw.find(open_tag)
        before = raw[:start]
        after_open = raw[start + len(open_tag) :]
        if close_tag in after_open:
            thought, rest = after_open.split(close_tag, 1)
            _, more_thought, clean_rest = _split_inline_thinking(rest)
            combined_thought = "\n".join(p.strip() for p in (thought, more_thought) if p.strip())
            combined_answer = (before + clean_rest).strip()
            return True, combined_thought, combined_answer
        # Unvollständiger/laufender Reasoning-Block ohne Closing-Tag
        return True, after_open.strip(), before.strip()
    return False, "", raw


def _is_potential_think_prefix(text: str) -> bool:
    stripped = text.lstrip()
    if not stripped.startswith("<"):
        return False
    return any(tag.startswith(stripped) for tag, _ in _INLINE_THINK_PATTERNS)


def run_single_item(
    client: Any,
    model: str,
    item: BenchmarkItem,
    max_tokens: int,
    temperature: float,
    extra_body: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Führt eine einzelne Anfrage per Streaming aus und misst Latenz-/Token-Metriken."""
    t_start = time.perf_counter()
    t_first_any: float | None = None
    t_first_answer: float | None = None
    chunks: list[str] = []
    reasoning_chunks: list[str] = []
    prompt_tokens: int | None = None
    completion_tokens: int | None = None
    reasoning_tokens_usage: int | None = None
    finish_reason: str | None = None
    err_msg: str | None = None

    try:
        req_kwargs: dict[str, Any] = {
            "model": model,
            "messages": [
                {"role": "system", "content": item.system_prompt},
                {"role": "user", "content": item.user_prompt},
            ],
            "max_tokens": max_tokens,
            "temperature": temperature,
            "stream": True,
            "stream_options": {"include_usage": True},
        }
        if extra_body:
            req_kwargs["extra_body"] = extra_body
        stream = client.chat.completions.create(**req_kwargs)
        for event in stream:
            usage = getattr(event, "usage", None)
            if usage:
                if getattr(usage, "prompt_tokens", None) is not None:
                    prompt_tokens = getattr(usage, "prompt_tokens", None)
                if getattr(usage, "completion_tokens", None) is not None:
                    completion_tokens = getattr(usage, "completion_tokens", None)
                ctd = getattr(usage, "completion_tokens_details", None)
                if ctd and getattr(ctd, "reasoning_tokens", None) is not None:
                    reasoning_tokens_usage = getattr(ctd, "reasoning_tokens", None)
            choices = getattr(event, "choices", None) or []
            if choices:
                fr = getattr(choices[0], "finish_reason", None)
                if fr:
                    finish_reason = fr
                delta = getattr(choices[0], "delta", None)
                if delta:
                    r_content = getattr(delta, "reasoning_content", None) or getattr(delta, "reasoning", None)
                    if r_content:
                        now = time.perf_counter()
                        if t_first_any is None:
                            t_first_any = now
                        reasoning_chunks.append(r_content)
                    content = getattr(delta, "content", None)
                    if content:
                        now = time.perf_counter()
                        if t_first_any is None:
                            t_first_any = now
                        chunks.append(content)
                        if t_first_answer is None:
                            if reasoning_chunks:
                                if "".join(chunks).strip():
                                    t_first_answer = now
                            else:
                                joined = "".join(chunks)
                                has_think_block, _, inline_ans = _split_inline_thinking(joined)
                                if has_think_block:
                                    if inline_ans.strip():
                                        t_first_answer = now
                                elif joined.strip() and not _is_potential_think_prefix(joined):
                                    t_first_answer = now
    except Exception as exc:
        err_msg = str(exc)

    t_end = time.perf_counter()
    raw_content = "".join(chunks)
    reasoning_text = "".join(reasoning_chunks)
    if reasoning_text:
        response_text = raw_content.strip()
    else:
        has_think_block, inline_thought, inline_ans = _split_inline_thinking(raw_content)
        if has_think_block:
            reasoning_text = inline_thought
            response_text = inline_ans
        else:
            response_text = raw_content.strip()

    total_ms = round((t_end - t_start) * 1000.0, 2)
    ttft_ms = round((t_first_any - t_start) * 1000.0, 2) if t_first_any else None
    ttfa_ms = round((t_first_answer - t_start) * 1000.0, 2) if t_first_answer else None

    if prompt_tokens is None:
        prompt_tokens = count_tokens_fallback(item.system_prompt + "\n" + item.user_prompt)
    reasoning_tokens = (
        reasoning_tokens_usage
        if reasoning_tokens_usage is not None
        else (count_tokens_fallback(reasoning_text) if reasoning_text else 0)
    )
    if completion_tokens is None:
        completion_tokens = (
            (count_tokens_fallback(reasoning_text) if reasoning_text else 0)
            + (count_tokens_fallback(response_text) if response_text else 0)
        )

    decode_s = (t_end - t_first_any) if t_first_any else 0.0
    tok_per_s = (
        round(completion_tokens / decode_s, 2)
        if decode_s > 0.01 and completion_tokens > 0
        else None
    )
    total_s = t_end - t_start
    e2e_tok_per_s = (
        round(completion_tokens / total_s, 2)
        if total_s > 0.01 and completion_tokens > 0
        else None
    )

    return {
        "timestamp": datetime.now(timezone.utc).isoformat(),
        "task_id": item.task_id,
        "task_group": item.task_group,
        "language": item.language,
        "eval_type": item.eval_type,
        "gold_label": item.gold_label,
        "choices": item.choices,
        "max_arch_ctx": item.max_arch_ctx,
        "prompt_truncated": item.prompt_truncated,
        "orig_prompt_chars": item.orig_prompt_chars or len(item.user_prompt),
        "sent_prompt_chars": item.sent_prompt_chars or len(item.user_prompt),
        "model": model,
        "ttft_ms": ttft_ms,
        "ttfa_ms": ttfa_ms,
        "total_latency_ms": total_ms,
        "decode_tokens_per_sec": tok_per_s,
        "e2e_tokens_per_sec": e2e_tok_per_s,
        "prompt_tokens": prompt_tokens,
        "completion_tokens": completion_tokens,
        "reasoning_tokens": reasoning_tokens,
        "reasoning_chars": len(reasoning_text),
        "response_chars": len(response_text),
        "finish_reason": finish_reason,
        "peak_vram_mb": query_vram_used_mb(),
        "response_text": response_text,
        "reasoning_text": reasoning_text,
        "reference_answer": item.reference_answer,
        "error": err_msg,
    }


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Benchmark-Runner für lokale LLM-Server und GWDG SAIA Baselines."
    )
    parser.add_argument("--backend", choices=("local", "saia"), default="local")
    parser.add_argument("--model", type=str, required=False, default="")
    parser.add_argument("--base-url", type=str, default="http://127.0.0.1:8080/v1")
    parser.add_argument("--data-dir", type=Path, default=default_data_dir())
    parser.add_argument("--items-file", type=Path, default=None, help="Optionale vorab extrahierte .json/.json.gz Items-Datei")
    parser.add_argument("--out-dir", type=Path, default=Path("results"))
    parser.add_argument("--run-name", type=str, default="")
    parser.add_argument(
        "--tasks",
        type=str,
        default=",".join(SUPPORTED_TASKS),
        help=f"Verfügbar: {','.join(SUPPORTED_TASKS)}",
    )
    parser.add_argument("--n-per-task", type=int, default=5, help="Pilot: 5, Hauptlauf: 30")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--max-tokens", type=int, default=512)
    parser.add_argument("--max-context-chars", type=int, default=16000)
    parser.add_argument("--context-policy", type=str, default="full", help="full | cap:<chars> | arch_limit")
    parser.add_argument("--engine", type=str, default="", help="Optionaler Engine-Name (z. B. strata, ninfer, ik_llama)")
    parser.add_argument("--engine-version", type=str, default="")
    parser.add_argument("--engine-flags", type=str, default="")
    parser.add_argument("--lane", type=str, default="lane1_single_turn")
    parser.add_argument("--server-pid", type=int, default=0, help="Optionale PID für /proc/<pid> RAM/SSD-Telemetrie")
    parser.add_argument("--temperature", type=float, default=0.0)
    thinking_grp = parser.add_mutually_exclusive_group()
    thinking_grp.add_argument("--disable-thinking", action="store_true")
    thinking_grp.add_argument("--enable-thinking", action="store_true")
    parser.add_argument("--reasoning-effort", type=str, default="", help="Optionales reasoning_effort (z. B. low, high, max)")
    parser.add_argument("--extra-body-json", type=str, default="")
    parser.add_argument("--env-file", type=Path, default=None)
    parser.add_argument("--max-retries", type=int, default=None, help="Wiederholungen bei 429/Timeout (Default: 5 für saia, 0 für local)")
    parser.add_argument("--request-delay", type=float, default=0.0, help="Pause in Sekunden zwischen Anfragen")
    parser.add_argument("--timeout", type=float, default=120.0, help="HTTP-Timeout in Sekunden")
    parser.add_argument("--max-consecutive-errors", type=int, default=3, help="Abbruch nach N aufeinanderfolgenden Fehlern (0 = aus)")
    parser.add_argument("--dry-run", action="store_true")
    if len(sys.argv) >= 3 and sys.argv[1] == "-f" and sys.argv[2].endswith(".json"):
        return parser.parse_args([])
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    load_env_safely(args.env_file)
    tasks = [t.strip() for t in args.tasks.split(",") if t.strip()]
    unknown = [t for t in tasks if t not in SUPPORTED_TASKS]
    if unknown:
        raise SystemExit(f"Unbekannte Tasks: {unknown}. Erlaubt: {SUPPORTED_TASKS}")

    if args.dry_run:
        print(
            json.dumps(
                {
                    "backend": args.backend,
                    "model": args.model or "(nicht gesetzt)",
                    "data_dir": str(args.data_dir),
                    "tasks": tasks,
                    "n_per_task": args.n_per_task,
                    "total_planned_items": len(tasks) * args.n_per_task,
                    "seed": args.seed,
                },
                indent=2,
                ensure_ascii=False,
            )
        )
        return

    if not args.model:
        raise SystemExit("Fehler: --model muss angegeben werden.")

    if args.items_file is not None and args.items_file.exists():
        import gzip
        if args.items_file.name.endswith(".gz"):
            raw_items = json.loads(gzip.decompress(args.items_file.read_bytes()).decode("utf-8"))
        else:
            raw_items = json.loads(args.items_file.read_text(encoding="utf-8"))
        known_fields = set(BenchmarkItem.__dataclass_fields__.keys())
        items = []
        for row in raw_items:
            if row.get("task_group") not in set(tasks):
                continue
            filtered = {k: v for k, v in row.items() if k in known_fields}
            up, trunc, orig_c, sent_c = apply_context_policy(filtered["user_prompt"], args.context_policy)
            filtered["user_prompt"] = up
            filtered["prompt_truncated"] = bool(filtered.get("prompt_truncated") or trunc)
            filtered["orig_prompt_chars"] = orig_c
            filtered["sent_prompt_chars"] = sent_c
            items.append(BenchmarkItem(**filtered))
    else:
        items = load_task_items(
            data_dir=args.data_dir,
            tasks=tasks,
            n_per_task=args.n_per_task,
            seed=args.seed,
            max_context_chars=args.max_context_chars,
        )

    if args.backend == "saia":
        api_key = os.environ.get("SAIA_API_KEY", "").strip()
        base_url = os.environ.get("SAIA_BASE_URL", "https://chat-ai.academiccloud.de/v1").strip()
        if not api_key:
            raise SystemExit("Fehler: SAIA_API_KEY fehlt (.env prüfen).")
    else:
        api_key = os.environ.get("LOCAL_API_KEY", "sk-local")
        base_url = args.base_url

    from openai import OpenAI

    client = OpenAI(api_key=api_key, base_url=base_url, timeout=args.timeout, max_retries=0)
    max_retries = args.max_retries if args.max_retries is not None else (5 if args.backend == "saia" else 0)

    safe_model = re.sub(r"[^a-zA-Z0-9._-]+", "_", args.model)
    run_name = args.run_name or f"{args.backend}_{safe_model}_n{args.n_per_task}"
    args.out_dir.mkdir(parents=True, exist_ok=True)
    out_file = args.out_dir / f"{run_name}.jsonl"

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

    extra_body: dict[str, Any] = {}
    if args.extra_body_json.strip():
        extra_body = json.loads(args.extra_body_json)
    if args.disable_thinking:
        ctk = dict(extra_body.get("chat_template_kwargs", {}))
        ctk["enable_thinking"] = False
        extra_body["chat_template_kwargs"] = ctk
    elif args.enable_thinking:
        ctk = dict(extra_body.get("chat_template_kwargs", {}))
        ctk["enable_thinking"] = True
        extra_body["chat_template_kwargs"] = ctk
    if args.reasoning_effort.strip():
        extra_body["reasoning_effort"] = args.reasoning_effort.strip()

    print(f"Starte {run_name}: {len(items)} Aufgaben ({len(done_ids)} bereits fertig) -> {out_file}", flush=True)
    consecutive_errors = 0
    with out_file.open("a", encoding="utf-8") as fh:
        for idx, item in enumerate(items, start=1):
            if item.task_id in done_ids:
                continue
            res: dict[str, Any] | None = None
            io_before = read_linux_proc_telemetry(args.server_pid if args.server_pid > 0 else None)
            for attempt in range(max_retries + 1):
                res = run_single_item(
                    client=client,
                    model=args.model,
                    item=item,
                    max_tokens=args.max_tokens,
                    temperature=args.temperature,
                    extra_body=extra_body or None,
                )
                err_msg = res.get("error")
                if not err_msg:
                    break
                err_low = err_msg.lower()
                is_daily = "per day" in err_low or "daily" in err_low
                is_retryable = any(
                    k in err_low
                    for k in ("429", "rate", "limit", "timeout", "timed out", "502", "503", "504", "connection", "overloaded")
                )
                if is_daily or not is_retryable or attempt >= max_retries:
                    break
                base_wait = 6.0 * (2 ** attempt) if ("429" in err_low or "rate" in err_low or "limit" in err_low) else 3.0 * (attempt + 1)
                wait_s = min(90.0, base_wait) + random.uniform(0.5, 2.5)
                print(
                    f"  [{idx}/{len(items)}] {item.task_id}: Retry {attempt + 1}/{max_retries} in {wait_s:.1f}s wegen: {err_msg[:120]}",
                    flush=True,
                )
                time.sleep(wait_s)

            io_after = read_linux_proc_telemetry(args.server_pid if args.server_pid > 0 else None)
            assert res is not None
            res["backend"] = args.backend
            res["api_model"] = args.model
            res["run_name"] = run_name
            res["model"] = run_name
            res["lane"] = args.lane
            if args.engine:
                res["engine"] = args.engine
            if args.engine_version:
                res["engine_version"] = args.engine_version
            if args.engine_flags:
                res["engine_flags"] = args.engine_flags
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
            if args.reasoning_effort.strip():
                res["reasoning_effort"] = args.reasoning_effort.strip()
            fh.write(json.dumps(res, ensure_ascii=False) + "\n")
            fh.flush()
            print(
                f"  [{idx}/{len(items)}] {item.task_id}: "
                f"TTFT={res['ttft_ms']}ms | Total={res['total_latency_ms']}ms | "
                f"Speed={res['decode_tokens_per_sec']} tok/s | Err={res['error']}",
                flush=True,
            )
            if res.get("error"):
                consecutive_errors += 1
                if args.max_consecutive_errors > 0 and consecutive_errors >= args.max_consecutive_errors:
                    print(
                        f"Abbruch nach {consecutive_errors} aufeinanderfolgenden Fehlern (Checkpoint bleibt erhalten).",
                        flush=True,
                    )
                    raise SystemExit(2)
            else:
                consecutive_errors = 0
            if args.request_delay > 0 and idx < len(items):
                time.sleep(args.request_delay)


if __name__ == "__main__":
    main()
