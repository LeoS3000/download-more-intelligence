"""Baut die harte, reine QA-Benchmark-Suite (0 % Coding) deterministisch für den Colab Full Run.

Erzeugt:
- hard_qa_v1_full.json.gz       : Lane 1 (Full-Context) & Lane 2 (pi-Style Micro-Harness)
- hard_qa_v1_short2k.json.gz    : Legacy-2K-Lane (strikt <= 1600 Prompt-Tokens, nur 2021-2023 Modelle)
- frames_wiki_corpus.json.gz    : Offline gecachte Wikimedia-Klartext-Artikel für google/frames-benchmark
- hard_qa_v1_manifest.json      : Audit-Manifest (SHA256, Coding-Ausschlüsse, Token-Perzentile)

Ausführung lokal oder aus full_run_colab.ipynb (Zelle 3).
"""

from __future__ import annotations

import argparse
import gzip
import hashlib
import json
import random
import re
import time
import urllib.parse
from pathlib import Path
from typing import Any

import pandas as pd
import requests

# Harte 0-%-Coding-Filter (case-insensitive Substring-Checks auf Metadaten)
LONGBENCH_EXCLUDED_SUBSTRINGS = (
    "code",
    "coding",
    "programming",
    "repository",
    "software",
    "debug",
    "repo qa",
)
MMLU_PRO_EXCLUDED_CATEGORIES = {
    "computer science",
    "cs",
    "coding",
    "software engineering",
}
MMLU_LABELS = "ABCDEFGHIJ"

WIKIMEDIA_USER_AGENT = (
    "DownloadMoreIntelligenceBenchmark/1.0 "
    "(Academic Bachelor Research Project; Leuphana University; Python requests)"
)


def count_tokens(text: str) -> int:
    try:
        import tiktoken

        enc = tiktoken.get_encoding("cl100k_base")
        return len(enc.encode(text, disallowed_special=()))
    except Exception:
        return max(1, len(text) // 4)


def _normalize_text(val: Any) -> str:
    if val is None:
        return ""
    if isinstance(val, (list, tuple)):
        return "\n".join(_normalize_text(x) for x in val if x is not None)
    if hasattr(val, "tolist"):
        return _normalize_text(val.tolist())
    return str(val).strip()


def is_coding_longbench_row(row: dict[str, Any]) -> bool:
    """True, falls ein LongBench-v2-Eintrag Coding/Repository-Bezug hat."""
    meta = " ".join(
        str(row.get(k, "") or "") for k in ("domain", "sub_domain", "task_type")
    ).lower()
    return any(tok in meta for tok in LONGBENCH_EXCLUDED_SUBSTRINGS)


def is_coding_mmlu_pro_row(row: dict[str, Any]) -> bool:
    """True, falls ein MMLU-Pro-Eintrag CS/Coding ist."""
    cat = str(row.get("category", "") or "").strip().lower()
    src = str(row.get("src", "") or "").strip().lower()
    if cat in MMLU_PRO_EXCLUDED_CATEGORIES:
        return True
    if any(tok in cat for tok in ("computer", "code", "coding", "program")):
        return True
    if "coding" in src or "leetcode" in src or "humaneval" in src:
        return True
    return False


def format_mcq_choices(options: list[str] | dict[str, str]) -> tuple[dict[str, str], str]:
    """Normalisiert MCQ-Optionen auf {"A": ..., "B": ...} und rendert einen Prompt-Block."""
    if isinstance(options, dict):
        ordered = {str(k).strip().upper(): str(v).strip() for k, v in options.items() if str(v).strip()}
    else:
        ordered = {
            MMLU_LABELS[i]: str(opt).strip()
            for i, opt in enumerate(options)
            if i < len(MMLU_LABELS) and opt is not None and str(opt).strip()
        }
    block = "\n".join(f"{k}) {v}" for k, v in ordered.items())
    return ordered, block


def extract_wiki_title(url: str) -> str | None:
    """Extrahiert den Artikeltitel aus einer en.wikipedia.org/wiki/... URL."""
    if not url or not isinstance(url, str):
        return None
    u = url.strip()
    if "/wiki/" not in u:
        return None
    parsed = urllib.parse.urlparse(u)
    host = parsed.netloc.lower()
    if "wikipedia.org" not in host:
        return None
    title = parsed.path.split("/wiki/", 1)[1]
    title = urllib.parse.unquote(title).split("#", 1)[0].strip()
    return title.replace("_", " ") if title else None


def extract_frames_wiki_urls(row: dict[str, Any]) -> list[str]:
    """Liest alle wikipedia_link_1..10 / wiki_links URLs aus einer FRAMES-Zeile."""
    urls: list[str] = []
    seen: set[str] = set()
    for i in range(1, 16):
        val = row.get(f"wikipedia_link_{i}")
        if isinstance(val, str) and val.strip().startswith("http"):
            u = val.strip()
            if u not in seen:
                seen.add(u)
                urls.append(u)
    wl = row.get("wiki_links")
    if isinstance(wl, list):
        for val in wl:
            if isinstance(val, str) and val.strip().startswith("http") and val.strip() not in seen:
                seen.add(val.strip())
                urls.append(val.strip())
    elif isinstance(wl, str) and wl.strip():
        for m in re.findall(r"https?://[^\s'\",\]\)]+", wl):
            if "wikipedia.org/wiki/" in m and m not in seen:
                seen.add(m)
                urls.append(m)
    return urls


def fetch_wikimedia_extract(
    title: str,
    lang: str = "en",
    timeout_s: float = 20.0,
    max_retries: int = 3,
    session: requests.Session | None = None,
) -> dict[str, Any]:
    """Ruft reinen Klartext über die offizielle Wikimedia-API ab (0 HTML)."""
    sess = session or requests.Session()
    api_url = f"https://{lang}.wikipedia.org/w/api.php"
    params = {
        "action": "query",
        "prop": "extracts",
        "explaintext": "1",
        "redirects": "1",
        "titles": title,
        "format": "json",
        "formatversion": "2",
    }
    headers = {"User-Agent": WIKIMEDIA_USER_AGENT}
    last_err = ""
    for attempt in range(1, max_retries + 1):
        try:
            resp = sess.get(api_url, params=params, headers=headers, timeout=timeout_s)
            if resp.status_code in (429, 502, 503, 504):
                time.sleep(2.0 * attempt)
                last_err = f"HTTP {resp.status_code}"
                continue
            resp.raise_for_status()
            data = resp.json()
            pages = data.get("query", {}).get("pages", [])
            if not pages:
                return {"title": title, "text": "", "missing": True, "error": "no_pages"}
            page = pages[0]
            if page.get("missing"):
                return {"title": title, "text": "", "missing": True, "error": "missing"}
            return {
                "title": page.get("title", title),
                "pageid": page.get("pageid"),
                "text": (page.get("extract") or "").strip(),
                "missing": False,
                "error": None,
            }
        except Exception as exc:
            last_err = f"{type(exc).__name__}: {exc}"
            time.sleep(1.5 * attempt)
    return {"title": title, "text": "", "missing": False, "error": last_err}


def _wiki_doc_id(title: str) -> str:
    slug = re.sub(r"[^a-zA-Z0-9]+", "_", title.lower()).strip("_")[:60]
    digest = hashlib.sha1(title.encode("utf-8")).hexdigest()[:8]
    return f"wiki_{slug}_{digest}"


def _build_lane1_extract_from_articles(articles: list[dict[str, Any]], max_chars_total: int = 48000) -> tuple[str, bool]:
    """Kombiniert gecachte Wikipedia-Extrakte deterministisch für Single-Turn Lane 1."""
    if not articles:
        return "", False
    per_art = max(1500, max_chars_total // len(articles))
    parts: list[str] = []
    truncated = False
    for art in articles:
        title = art.get("title", "Unknown")
        txt = (art.get("text") or "").strip()
        if not txt:
            continue
        if len(txt) > per_art:
            txt = txt[:per_art] + "\n...[article excerpt truncated for single-turn cap]..."
            truncated = True
        parts.append(f"### {title}\n{txt}")
    return "\n\n".join(parts), truncated


def _write_json_gz(path: Path, payload: Any) -> str:
    raw = json.dumps(payload, ensure_ascii=False).encode("utf-8")
    compressed = gzip.compress(raw, compresslevel=6)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(compressed)
    return hashlib.sha256(compressed).hexdigest()


def load_json_gz(path: Path) -> Any:
    return json.loads(gzip.decompress(path.read_bytes()).decode("utf-8"))


def _make_item(
    *,
    task_id: str,
    task_group: str,
    language: str,
    system_prompt: str,
    user_prompt: str,
    reference_answer: str,
    eval_type: str = "judge_ref",
    choices: dict[str, str] | None = None,
    gold_label: str = "",
    doc_ids: list[str] | None = None,
    source: str = "",
    corpus_docs: list[dict[str, str]] | None = None,
    prompt_truncated: bool = False,
) -> dict[str, Any]:
    prompt_toks = count_tokens(system_prompt + "\n" + user_prompt)
    rec: dict[str, Any] = {
        "task_id": task_id,
        "task_group": task_group,
        "language": language,
        "system_prompt": system_prompt,
        "user_prompt": user_prompt,
        "reference_answer": reference_answer,
        "eval_type": eval_type,
        "choices": choices,
        "gold_label": gold_label,
        "doc_ids": doc_ids or [],
        "source": source,
        "prompt_tokens_est": prompt_toks,
        "prompt_truncated": prompt_truncated,
    }
    if corpus_docs is not None:
        rec["corpus_docs"] = corpus_docs
    return rec


def filter_short2k_items(
    items: list[dict[str, Any]],
    max_prompt_tokens: int = 1600,
    max_per_task: int = 15,
) -> list[dict[str, Any]]:
    """Wählt strikt Legacy-2K-taugliche Aufgaben (<= max_prompt_tokens)."""
    selected: list[dict[str, Any]] = []
    counts: dict[str, int] = {}
    for item in items:
        toks = item.get("prompt_tokens_est")
        if toks is None:
            toks = count_tokens(item.get("system_prompt", "") + "\n" + item.get("user_prompt", ""))
        if toks <= max_prompt_tokens:
            tg = item["task_group"]
            if counts.get(tg, 0) < max_per_task:
                selected.append(item)
                counts[tg] = counts.get(tg, 0) + 1
    return selected


def _resolve_local_parquet(data_dirs: list[Path], rel_path: str) -> Path | None:
    for d in data_dirs:
        p = d / rel_path
        if p.exists():
            return p
    return None


def _build_longbench_v2(n: int, rng: random.Random, audit: dict[str, Any]) -> list[dict[str, Any]]:
    from datasets import load_dataset

    ds = load_dataset("zai-org/LongBench-v2", split="train")
    candidates = []
    excluded_code = 0
    for row in ds:
        r = dict(row)
        if is_coding_longbench_row(r):
            excluded_code += 1
            continue
        length_bucket = str(r.get("length", "") or "").lower()
        if length_bucket not in ("short", "medium"):
            continue
        choices, block = format_mcq_choices(
            {
                "A": r.get("choice_A", ""),
                "B": r.get("choice_B", ""),
                "C": r.get("choice_C", ""),
                "D": r.get("choice_D", ""),
            }
        )
        ans = str(r.get("answer", "") or "").strip().upper()
        if ans not in choices or not r.get("context") or not r.get("question"):
            continue
        candidates.append((r, choices, block, ans))
    rng.shuffle(candidates)
    audit["longbench_v2"] = {"excluded_coding": excluded_code, "eligible_pool": len(candidates)}
    sys_prompt = (
        "You are an expert reading comprehension assistant. Read the document carefully and "
        "answer the multiple-choice question. Finish with a single line: 'ANSWER: <LETTER>'."
    )
    items = []
    for r, choices, block, ans in candidates[:n]:
        rid = str(r.get("_id") or r.get("id") or len(items))
        ctx = str(r["context"]).strip()
        items.append(
            _make_item(
                task_id=f"longbench_v2_{rid}",
                task_group="longbench_v2",
                language="EN",
                system_prompt=sys_prompt,
                user_prompt=f"Document:\n{ctx}\n\nQuestion:\n{r['question']}\n\nChoices:\n{block}\n\nReply with 'ANSWER: <LETTER>'.",
                reference_answer=f"{ans}) {choices[ans]}",
                eval_type="mcq_exact",
                choices=choices,
                gold_label=ans,
                source="zai-org/LongBench-v2",
                corpus_docs=[{"doc_id": f"lb2_{rid}", "title": str(r.get("sub_domain") or "Document"), "text": ctx}],
            )
        )
    return items


def _build_musique(n: int, rng: random.Random, audit: dict[str, Any]) -> list[dict[str, Any]]:
    from datasets import load_dataset

    ds = load_dataset("bdsaglam/musique", "answerable", split="validation")
    rows = [dict(r) for r in ds if r.get("answerable", True) and r.get("answer")]
    rng.shuffle(rows)
    audit["musique"] = {"eligible_pool": len(rows)}
    sys_prompt = (
        "You are a careful multi-hop question answering assistant. Synthesize facts strictly from "
        "the provided paragraphs and give a concise, exact final answer."
    )
    items = []
    for r in rows[:n]:
        rid = str(r.get("id") or len(items))
        paras = r.get("paragraphs") or []
        doc_blocks = []
        corpus_docs = []
        for idx, p in enumerate(paras):
            title = str(p.get("title") or f"Passage {idx + 1}")
            text = str(p.get("paragraph_text") or p.get("text") or "").strip()
            if not text:
                continue
            doc_blocks.append(f"[{idx + 1}] {title}\n{text}")
            corpus_docs.append({"doc_id": f"mus_{rid}_p{idx + 1}", "title": title, "text": text})
        aliases = r.get("answer_aliases") or []
        ref = str(r["answer"]).strip()
        if aliases:
            ref = f"{ref} (aliases: {', '.join(str(a) for a in aliases[:4])})"
        items.append(
            _make_item(
                task_id=f"musique_{rid}",
                task_group="musique",
                language="EN",
                system_prompt=sys_prompt,
                user_prompt=f"Passages:\n" + "\n\n".join(doc_blocks) + f"\n\nQuestion:\n{r['question']}",
                reference_answer=ref,
                eval_type="judge_ref",
                source="bdsaglam/musique",
                corpus_docs=corpus_docs,
            )
        )
    return items


def _build_frames(
    n: int,
    rng: random.Random,
    wiki_cache: dict[str, dict[str, Any]],
    fetch_wiki: bool,
    wiki_delay_s: float,
    audit: dict[str, Any],
) -> list[dict[str, Any]]:
    from datasets import load_dataset

    ds = load_dataset("google/frames-benchmark", split="test")
    rows = [dict(r) for r in ds if r.get("Prompt") and r.get("Answer")]
    rng.shuffle(rows)
    sess = requests.Session()
    fetched_new = 0
    missing_cnt = 0
    items: list[dict[str, Any]] = []
    for r in rows:
        if len(items) >= n:
            break
        urls = extract_frames_wiki_urls(r)
        if not urls:
            continue
        doc_ids: list[str] = []
        articles: list[dict[str, Any]] = []
        for u in urls[:10]:
            title = extract_wiki_title(u)
            if not title:
                continue
            did = _wiki_doc_id(title)
            if did not in wiki_cache:
                if fetch_wiki:
                    lang_match = re.match(r"https?://([a-z-]+)\.wikipedia\.org", u.lower())
                    lang = lang_match.group(1) if lang_match else "en"
                    art = fetch_wikimedia_extract(title, lang=lang, session=sess)
                    art["url"] = u
                    art["doc_id"] = did
                    wiki_cache[did] = art
                    fetched_new += 1
                    if wiki_delay_s > 0:
                        time.sleep(wiki_delay_s)
                else:
                    missing_cnt += 1
                    continue
            art = wiki_cache[did]
            if (art.get("text") or "").strip():
                doc_ids.append(did)
                articles.append(art)
        if not articles:
            continue
        rid = str(r.get("Unnamed: 0") or r.get("id") or len(items))
        combined, truncated = _build_lane1_extract_from_articles(articles)
        items.append(
            _make_item(
                task_id=f"frames_{rid}",
                task_group="frames",
                language="EN",
                system_prompt=(
                    "You are a rigorous multi-hop research analyst. Answer the question strictly "
                    "using the provided Wikipedia article excerpts. State your final answer clearly."
                ),
                user_prompt=f"Wikipedia Excerpts:\n{combined}\n\nQuestion:\n{r['Prompt']}",
                reference_answer=_normalize_text(r["Answer"]),
                eval_type="judge_ref",
                doc_ids=doc_ids,
                source="google/frames-benchmark",
                prompt_truncated=truncated,
            )
        )
    audit["frames"] = {
        "eligible_pool": len(rows),
        "selected": len(items),
        "wiki_fetched_new": fetched_new,
        "wiki_cache_size": len(wiki_cache),
        "wiki_skipped_offline": missing_cnt,
    }
    return items


def _build_financebench(n: int, rng: random.Random, data_dirs: list[Path], audit: dict[str, Any]) -> list[dict[str, Any]]:
    local = _resolve_local_parquet(data_dirs, "financebench/open_sample.parquet")
    if local is not None:
        df = pd.read_parquet(local)
        rows = df.to_dict(orient="records")
    else:
        from datasets import load_dataset

        ds = load_dataset("virattt/financebench", split="train")
        rows = [dict(r) for r in ds]
    rng.shuffle(rows)
    audit["financebench"] = {"eligible_pool": len(rows), "source": str(local or "hf:virattt/financebench")}
    sys_prompt = (
        "You are a precise financial analyst reviewing corporate filings. Answer strictly based on "
        "the provided evidence. Show exact calculations and units when numerical."
    )
    items = []
    for idx, r in enumerate(rows[:n]):
        ctx = _normalize_text(r.get("context") or r.get("evidence") or r.get("justification") or r.get("document"))
        q = _normalize_text(r.get("question"))
        ans = _normalize_text(r.get("answer"))
        if not q or not ans:
            continue
        rid = _normalize_text(r.get("financebench_id") or idx)
        items.append(
            _make_item(
                task_id=f"financebench_{rid}",
                task_group="financebench",
                language="EN",
                system_prompt=sys_prompt,
                user_prompt=f"Filing Context:\n{ctx}\n\nQuestion:\n{q}" if ctx else f"Question:\n{q}",
                reference_answer=ans,
                eval_type="judge_ref",
                source="virattt/financebench",
                corpus_docs=[{"doc_id": f"fb_{rid}", "title": "Filing Evidence", "text": ctx}] if ctx else [],
            )
        )
    return items


def _build_cuad_full(n: int, rng: random.Random, data_dirs: list[Path], audit: dict[str, Any]) -> list[dict[str, Any]]:
    local = _resolve_local_parquet(data_dirs, "cuad_ragbench/test.parquet")
    if local is None:
        raise FileNotFoundError("cuad_ragbench/test.parquet nicht in data_dirs gefunden.")
    df = pd.read_parquet(local)
    indices = list(range(len(df)))
    rng.shuffle(indices)
    audit["cuad"] = {"eligible_pool": len(df), "source": str(local), "truncated": False}
    sys_prompt = (
        "You are a precise legal contract analyst. Answer solely based on the provided contract "
        "excerpts. If the information is missing, state so explicitly."
    )
    items = []
    for idx in indices[:n]:
        row = df.iloc[idx]
        docs = _normalize_text(row.get("documents"))
        rid = str(row.get("id", idx))
        items.append(
            _make_item(
                task_id=f"cuad_{rid}",
                task_group="cuad",
                language="EN",
                system_prompt=sys_prompt,
                user_prompt=f"Contract excerpts:\n{docs}\n\nQuestion:\n{row.get('question', '')}",
                reference_answer=_normalize_text(row.get("response")),
                eval_type="judge_ref",
                source="galileo-ai/ragbench:cuad",
                corpus_docs=[{"doc_id": f"cuad_{rid}", "title": "Contract", "text": docs}],
            )
        )
    return items


def _build_mmlu_pro(n: int, rng: random.Random, audit: dict[str, Any]) -> list[dict[str, Any]]:
    from datasets import load_dataset

    ds = load_dataset("TIGER-Lab/MMLU-Pro", split="test")
    candidates = []
    excluded_code = 0
    for row in ds:
        r = dict(row)
        if is_coding_mmlu_pro_row(r):
            excluded_code += 1
            continue
        opts, block = format_mcq_choices(list(r.get("options") or []))
        ans = str(r.get("answer", "") or "").strip().upper()
        if ans not in opts or not r.get("question"):
            continue
        candidates.append((r, opts, block, ans))
    rng.shuffle(candidates)
    audit["mmlu_pro"] = {"excluded_coding": excluded_code, "eligible_pool": len(candidates)}
    sys_prompt = (
        "You are a knowledgeable analytical assistant. Solve the multiple-choice question carefully "
        "and end your response with a single line: 'ANSWER: <LETTER>'."
    )
    items = []
    for r, opts, block, ans in candidates[:n]:
        rid = str(r.get("question_id") or len(items))
        items.append(
            _make_item(
                task_id=f"mmlu_pro_{rid}",
                task_group="mmlu_pro",
                language="EN",
                system_prompt=sys_prompt,
                user_prompt=f"Question ({r.get('category', 'general')}):\n{r['question']}\n\nChoices:\n{block}\n\nReply with 'ANSWER: <LETTER>'.",
                reference_answer=f"{ans}) {opts[ans]}",
                eval_type="mcq_exact",
                choices=opts,
                gold_label=ans,
                source="TIGER-Lab/MMLU-Pro",
            )
        )
    return items


def _parse_avemio_row(row: dict[str, Any]) -> tuple[str, str, str, str]:
    """Extrahiert (system_prompt, context, question, answer) für beide avemio-Schemas."""
    ctx = _normalize_text(row.get("context") or row.get("contexts") or row.get("documents"))
    q = _normalize_text(row.get("question") or row.get("query"))
    ans = _normalize_text(row.get("answer") or row.get("response") or row.get("ground_truth"))
    sys_ovr = ""
    if not (ctx and q and ans):
        inst = _normalize_text(row.get("Instruction"))
        chosen = _normalize_text(row.get("Chosen"))
        sys_ovr = _normalize_text(row.get("System"))
        if inst and "\nKontext:\n" in inst:
            q_part, ctx_part = inst.split("\nKontext:\n", 1)
            q = q or q_part.strip()
            ctx = ctx or ctx_part.strip()
        elif inst:
            q = q or inst
        ans = ans or chosen
    return sys_ovr, ctx, q, ans


def _build_avemio_hard(n: int, rng: random.Random, data_dirs: list[Path], audit: dict[str, Any]) -> list[dict[str, Any]]:
    local = _resolve_local_parquet(data_dirs, "avemio_german_rag_hard/all.parquet")
    if local is None:
        raise FileNotFoundError("avemio_german_rag_hard/all.parquet nicht in data_dirs gefunden.")
    df = pd.read_parquet(local)
    indices = list(range(len(df)))
    rng.shuffle(indices)
    audit["avemio_hard"] = {"eligible_pool": len(df), "source": str(local), "truncated": False}
    default_sys_prompt = (
        "Du bist ein präziser Unternehmensassistent. Antworte auf Deutsch ausschließlich anhand "
        "der bereitgestellten Kontextdokumente. Wenn eine Information fehlt, sage es explizit."
    )
    items = []
    for idx in indices:
        if len(items) >= n:
            break
        row = df.iloc[idx].to_dict()
        sys_ovr, ctx, q, ans = _parse_avemio_row(row)
        if not q or not ans:
            continue
        rid = str(row.get("id", idx))
        items.append(
            _make_item(
                task_id=f"avemio_hard_{rid}",
                task_group="avemio_hard",
                language="DE",
                system_prompt=sys_ovr or default_sys_prompt,
                user_prompt=f"Kontext:\n{ctx}\n\nFrage:\n{q}" if ctx else q,
                reference_answer=ans,
                eval_type="judge_ref",
                source="avemio/German-RAG-LLM-HARD",
                corpus_docs=[{"doc_id": f"avemio_{rid}", "title": "Dokument", "text": ctx or q}],
            )
        )
    return items


def _build_bgb_law_qa(n: int, rng: random.Random, audit: dict[str, Any]) -> list[dict[str, Any]]:
    from datasets import load_dataset

    ds = load_dataset("DomainLLM/bgb_law_qa_w_context_k10", split="test")
    rows = [dict(r) for r in ds if r.get("question") and r.get("answer")]
    rng.shuffle(rows)
    audit["bgb_law_qa"] = {"eligible_pool": len(rows)}
    sys_prompt = (
        "Du bist ein präziser juristischer Assistent für deutsches Zivilrecht (BGB). "
        "Beantworte die Frage auf Deutsch ausschließlich auf Grundlage der gegebenen Kontextabschnitte."
    )
    items = []
    for idx, r in enumerate(rows[:n]):
        ctx = _normalize_text(r.get("context") or r.get("reference_contexts"))
        rid = str(r.get("row_id") or idx)
        items.append(
            _make_item(
                task_id=f"bgb_law_qa_{rid}",
                task_group="bgb_law_qa",
                language="DE",
                system_prompt=sys_prompt,
                user_prompt=f"Rechtskontext:\n{ctx}\n\nFrage:\n{r['question']}",
                reference_answer=_normalize_text(r["answer"]),
                eval_type="judge_ref",
                source="DomainLLM/bgb_law_qa_w_context_k10",
                corpus_docs=[{"doc_id": f"bgb_{rid}", "title": "BGB Kontext", "text": ctx}],
            )
        )
    return items


def _build_finqa_anchor(n: int, rng: random.Random, data_dirs: list[Path], audit: dict[str, Any]) -> list[dict[str, Any]]:
    local = _resolve_local_parquet(data_dirs, "ragbench_business/finqa_test.parquet")
    if local is None:
        return []
    df = pd.read_parquet(local)
    indices = list(range(len(df)))
    rng.shuffle(indices)
    audit["finqa"] = {"eligible_pool": len(df), "source": str(local)}
    sys_prompt = (
        "You are a precise financial analyst. Show brief calculations and state the final numeric "
        "answer clearly based strictly on the provided financial excerpt."
    )
    items = []
    for idx in indices[:n]:
        row = df.iloc[idx]
        docs = _normalize_text(row.get("documents"))
        rid = str(row.get("id", idx))
        items.append(
            _make_item(
                task_id=f"finqa_{rid}",
                task_group="finqa",
                language="EN",
                system_prompt=sys_prompt,
                user_prompt=f"Financial excerpts:\n{docs}\n\nQuestion:\n{row.get('question', '')}",
                reference_answer=_normalize_text(row.get("response")),
                eval_type="judge_ref",
                source="galileo-ai/ragbench:finqa",
                corpus_docs=[{"doc_id": f"finqa_{rid}", "title": "Financial Excerpt", "text": docs}],
            )
        )
    return items


def build_suite(
    *,
    out_dir: Path,
    data_dirs: list[Path],
    n_per_task: int = 15,
    include_finqa_anchor: bool = True,
    seed: int = 42,
    fetch_wiki: bool = True,
    wiki_delay_s: float = 0.25,
    tasks: list[str] | None = None,
) -> dict[str, Any]:
    out_dir.mkdir(parents=True, exist_ok=True)
    rng = random.Random(seed)
    wiki_path = out_dir / "frames_wiki_corpus.json.gz"
    wiki_cache: dict[str, dict[str, Any]] = load_json_gz(wiki_path) if wiki_path.exists() else {}

    default_tasks = [
        "longbench_v2",
        "musique",
        "frames",
        "financebench",
        "cuad",
        "mmlu_pro",
        "avemio_hard",
        "bgb_law_qa",
    ]
    if include_finqa_anchor:
        default_tasks.append("finqa")
    active = tasks or default_tasks

    audit: dict[str, Any] = {}
    all_items: list[dict[str, Any]] = []

    builders = {
        "longbench_v2": lambda: _build_longbench_v2(n_per_task, rng, audit),
        "musique": lambda: _build_musique(n_per_task, rng, audit),
        "frames": lambda: _build_frames(n_per_task, rng, wiki_cache, fetch_wiki, wiki_delay_s, audit),
        "financebench": lambda: _build_financebench(n_per_task, rng, data_dirs, audit),
        "cuad": lambda: _build_cuad_full(n_per_task, rng, data_dirs, audit),
        "mmlu_pro": lambda: _build_mmlu_pro(n_per_task, rng, audit),
        "avemio_hard": lambda: _build_avemio_hard(n_per_task, rng, data_dirs, audit),
        "bgb_law_qa": lambda: _build_bgb_law_qa(n_per_task, rng, audit),
        "finqa": lambda: _build_finqa_anchor(n_per_task, rng, data_dirs, audit),
    }

    for t in active:
        if t not in builders:
            raise ValueError(f"Unbekannte Task-Gruppe: {t}")
        print(f"Baue {t} (n={n_per_task})...", flush=True)
        built = builders[t]()
        all_items.extend(built)
        print(f"  -> {len(built)} Items fertig.", flush=True)

    # Für Legacy-2K-Lane: strikt <= 1600 Prompt-Tokens
    short2k_items = filter_short2k_items(all_items, max_prompt_tokens=1600, max_per_task=n_per_task)

    full_path = out_dir / "hard_qa_v1_full.json.gz"
    short_path = out_dir / "hard_qa_v1_short2k.json.gz"
    manifest_path = out_dir / "hard_qa_v1_manifest.json"

    wiki_sha = _write_json_gz(wiki_path, wiki_cache)
    full_sha = _write_json_gz(full_path, all_items)
    short_sha = _write_json_gz(short_path, short2k_items)

    # Kompakte Zusammenfassung
    by_group: dict[str, dict[str, Any]] = {}
    for tg in active:
        g_items = [x for x in all_items if x["task_group"] == tg]
        toks = sorted(x["prompt_tokens_est"] for x in g_items)
        by_group[tg] = {
            "full_n": len(g_items),
            "short2k_n": sum(1 for x in short2k_items if x["task_group"] == tg),
            "eval_type": g_items[0]["eval_type"] if g_items else None,
            "language": g_items[0]["language"] if g_items else None,
            "median_prompt_toks": toks[len(toks) // 2] if toks else None,
            "max_prompt_toks": toks[-1] if toks else None,
        }

    manifest = {
        "schema_version": "hard_qa_v1",
        "seed": seed,
        "n_per_task": n_per_task,
        "total_full_items": len(all_items),
        "total_short2k_items": len(short2k_items),
        "wiki_corpus_articles": len(wiki_cache),
        "files": {
            "hard_qa_v1_full.json.gz": {"sha256": full_sha},
            "hard_qa_v1_short2k.json.gz": {"sha256": short_sha},
            "frames_wiki_corpus.json.gz": {"sha256": wiki_sha},
        },
        "groups": by_group,
        "audit": audit,
    }
    manifest_path.write_text(json.dumps(manifest, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"Suite geschrieben nach {out_dir} (full={len(all_items)}, short2k={len(short2k_items)}, wiki={len(wiki_cache)})")
    return manifest


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Baut hard_qa_v1 (0% Coding) + offline FRAMES-Wiki-Korpus.")
    p.add_argument("--out-dir", type=Path, default=Path("/content/drive/MyDrive/forschungsmethoden_datasets/hard_qa_v1"))
    p.add_argument(
        "--data-dirs",
        nargs="+",
        type=Path,
        default=[
            Path("/content/drive/MyDrive/forschungsmethoden_datasets"),
            Path("data/pilot_local"),
            Path("data/drive_staging"),
        ],
    )
    p.add_argument("--n-per-task", type=int, default=15)
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--no-finqa-anchor", action="store_true")
    p.add_argument("--offline-only", action="store_true", help="Keine Wikimedia-API-Abfragen ausführen")
    p.add_argument("--wiki-delay", type=float, default=0.25)
    p.add_argument("--tasks", type=str, default="")
    p.add_argument("--dry-run", action="store_true")
    return p.parse_args()


def main() -> None:
    args = parse_args()
    tasks = [t.strip() for t in args.tasks.split(",") if t.strip()] or None
    if args.dry_run:
        planned = tasks or [
            "longbench_v2",
            "musique",
            "frames",
            "financebench",
            "cuad",
            "mmlu_pro",
            "avemio_hard",
            "bgb_law_qa",
            *([] if args.no_finqa_anchor else ["finqa"]),
        ]
        print(
            json.dumps(
                {
                    "out_dir": str(args.out_dir),
                    "data_dirs": [str(d) for d in args.data_dirs],
                    "tasks": planned,
                    "n_per_task": args.n_per_task,
                    "total_planned_full": len(planned) * args.n_per_task,
                    "seed": args.seed,
                    "fetch_wiki": not args.offline_only,
                },
                indent=2,
            )
        )
        return
    build_suite(
        out_dir=args.out_dir,
        data_dirs=args.data_dirs,
        n_per_task=args.n_per_task,
        include_finqa_anchor=not args.no_finqa_anchor,
        seed=args.seed,
        fetch_wiki=not args.offline_only,
        wiki_delay_s=args.wiki_delay,
        tasks=tasks,
    )


if __name__ == "__main__":
    main()
