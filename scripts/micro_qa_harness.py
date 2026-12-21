"""Minimalistisches pi-Style Read-Only QA Micro-Harness (Lane 2 — 0 % Coding, 100 % Offline).

Angelehnt an das minimalistische pi-Prinzip (~150-Wörter-System-Prompt, winzige Tool-Oberfläche):
- search_docs(query, k=4)     : deterministisches lokales BM25 über eingefrorene Korpus-Chunks
- read_chunk(doc_id, start, end) : liefert gezielten Ausschnitt (max. 2400 Zeichen/Call)
- calc(expr)                  : sicherer AST-Taschenrechner (nur + - * / ** (), kein exec/import!)

Unterstützt OpenAI tool_calls sowie einen Text-JSON-Fallback-Parser für GGUF-Engines.
"""

from __future__ import annotations

import ast
import json
import math
import operator
import re
import time
from dataclasses import dataclass
from typing import Any

SYSTEM_PROMPT_PI_QA = (
    "You are a concise, evidence-grounded QA research assistant working strictly offline. "
    "Use the provided read-only tools to inspect the frozen document corpus before answering. "
    "Tools: search_docs(query, k), read_chunk(doc_id, start, end), calc(expr). "
    "Workflow: search for relevant passages, read the exact span needed, verify any arithmetic "
    "with calc, then answer directly in the question's language (EN or DE). "
    "Do not guess facts missing from the corpus. Keep your final answer precise and cite doc_ids."
)

OPENAI_TOOLS: list[dict[str, Any]] = [
    {
        "type": "function",
        "function": {
            "name": "search_docs",
            "description": "Search the frozen local document corpus with BM25 and return matching doc_id spans.",
            "parameters": {
                "type": "object",
                "properties": {
                    "query": {"type": "string", "description": "Search keywords"},
                    "k": {"type": "integer", "description": "Max results (1-8)", "default": 4},
                },
                "required": ["query"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "read_chunk",
            "description": "Read a character span from a document by doc_id (max 2400 chars per call).",
            "parameters": {
                "type": "object",
                "properties": {
                    "doc_id": {"type": "string"},
                    "start": {"type": "integer", "default": 0},
                    "end": {"type": "integer", "default": 2000},
                },
                "required": ["doc_id"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "calc",
            "description": "Evaluate a pure arithmetic expression (+, -, *, /, **, parentheses).",
            "parameters": {
                "type": "object",
                "properties": {"expr": {"type": "string"}},
                "required": ["expr"],
            },
        },
    },
]

_SAFE_BINOPS = {
    ast.Add: operator.add,
    ast.Sub: operator.sub,
    ast.Mult: operator.mul,
    ast.Div: operator.truediv,
    ast.Pow: operator.pow,
}
_SAFE_UNARY = {ast.UAdd: operator.pos, ast.USub: operator.neg}


def safe_calc(expr: str) -> str:
    """Wertet ausschließlich sichere Arithmetik per AST aus (lehnt import/exec/Attribute ab)."""
    if len(expr) > 200:
        raise ValueError("Expression zu lang (max 200 Zeichen).")
    tree = ast.parse(expr, mode="eval")

    def _eval(node: ast.AST) -> float:
        if isinstance(node, ast.Expression):
            return _eval(node.body)
        if isinstance(node, ast.Constant) and isinstance(node.value, (int, float)) and not isinstance(node.value, bool):
            return float(node.value)
        if isinstance(node, ast.UnaryOp) and type(node.op) in _SAFE_UNARY:
            return _SAFE_UNARY[type(node.op)](_eval(node.operand))
        if isinstance(node, ast.BinOp) and type(node.op) in _SAFE_BINOPS:
            left = _eval(node.left)
            right = _eval(node.right)
            if isinstance(node.op, ast.Pow) and abs(right) > 100:
                raise ValueError("Exponent zu groß.")
            return _SAFE_BINOPS[type(node.op)](left, right)
        raise ValueError(f"Nicht erlaubter AST-Knoten: {type(node).__name__}")

    val = _eval(tree)
    if math.isfinite(val) and abs(val - round(val)) < 1e-12:
        return str(int(round(val)))
    return f"{val:.6g}"


def _tokenize(text: str) -> list[str]:
    return re.findall(r"[a-zA-Z0-9äöüÄÖÜß]+", text.lower())


@dataclass
class _Chunk:
    doc_id: str
    title: str
    start: int
    end: int
    text: str
    tokens: list[str]


class LocalDocCorpus:
    """Deterministischer Offline-BM25-Index über die eingefrorenen Dokumente einer Aufgabe."""

    def __init__(self, docs: list[dict[str, str]], chunk_chars: int = 1200, overlap: int = 200) -> None:
        self.docs_by_id: dict[str, dict[str, str]] = {}
        self.chunks: list[_Chunk] = []
        for d in docs:
            did = str(d.get("doc_id", "")).strip()
            text = str(d.get("text", "") or "")
            title = str(d.get("title", did))
            if not did or not text:
                continue
            self.docs_by_id[did] = {"doc_id": did, "title": title, "text": text}
            step = max(200, chunk_chars - overlap)
            for start in range(0, len(text), step):
                end = min(len(text), start + chunk_chars)
                seg = text[start:end]
                self.chunks.append(_Chunk(did, title, start, end, seg, _tokenize(title + " " + seg)))
                if end >= len(text):
                    break
        self._n = len(self.chunks) or 1
        self._avgdl = sum(len(c.tokens) for c in self.chunks) / self._n
        self._df: dict[str, int] = {}
        for c in self.chunks:
            for tok in set(c.tokens):
                self._df[tok] = self._df.get(tok, 0) + 1

    def search_docs(self, query: str, k: int = 4) -> list[dict[str, Any]]:
        k = max(1, min(8, int(k)))
        q_toks = _tokenize(query)
        if not q_toks or not self.chunks:
            return []
        k1, b = 1.5, 0.75
        scored: list[tuple[float, _Chunk]] = []
        for c in self.chunks:
            if not c.tokens:
                continue
            dl = len(c.tokens)
            tf_map: dict[str, int] = {}
            for t in c.tokens:
                tf_map[t] = tf_map.get(t, 0) + 1
            score = 0.0
            for qt in q_toks:
                tf = tf_map.get(qt, 0)
                if tf == 0:
                    continue
                df = self._df.get(qt, 0)
                idf = math.log((self._n - df + 0.5) / (df + 0.5) + 1.0)
                denom = tf + k1 * (1.0 - b + b * dl / max(1e-6, self._avgdl))
                score += idf * (tf * (k1 + 1.0)) / denom
            if score > 0:
                scored.append((score, c))
        scored.sort(key=lambda pair: (-pair[0], pair[1].doc_id, pair[1].start))
        return [
            {
                "doc_id": c.doc_id,
                "title": c.title,
                "start": c.start,
                "end": c.end,
                "score": round(s, 3),
                "snippet": c.text[:280].replace("\n", " "),
            }
            for s, c in scored[:k]
        ]

    def read_chunk(self, doc_id: str, start: int = 0, end: int = 2000, max_span: int = 2400) -> dict[str, Any]:
        doc = self.docs_by_id.get(str(doc_id).strip())
        if doc is None:
            raise KeyError(f"Unbekannte doc_id: {doc_id}")
        text = doc["text"]
        s = max(0, int(start))
        e = min(len(text), int(end))
        if e <= s:
            e = min(len(text), s + max_span)
        if e - s > max_span:
            e = s + max_span
        return {
            "doc_id": doc["doc_id"],
            "title": doc["title"],
            "start": s,
            "end": e,
            "total_chars": len(text),
            "text": text[s:e],
        }


def parse_fallback_tool_call(text: str) -> dict[str, Any] | None:
    """Fallback-Parser für Engines, die Tool-Calls als JSON-Block im Text ausgeben."""
    if not text:
        return None
    decoder = json.JSONDecoder()
    for m in re.finditer(r"\{", text):
        try:
            obj, _ = decoder.raw_decode(text, m.start())
        except json.JSONDecodeError:
            continue
        if not isinstance(obj, dict):
            continue
        name = obj.get("name") or obj.get("tool")
        if name not in ("search_docs", "read_chunk", "calc"):
            continue
        args = obj.get("arguments") if "arguments" in obj else obj.get("args", {})
        if isinstance(args, str):
            try:
                args = json.loads(args)
            except json.JSONDecodeError:
                continue
        if not isinstance(args, dict):
            continue
        return {"id": "fallback_1", "name": name, "arguments": args}
    return None


def execute_tool(corpus: LocalDocCorpus, name: str, args: dict[str, Any]) -> tuple[str, bool]:
    """Führt ein sicheres Read-Only-Tool aus. Gibt (json_result, is_error) zurück."""
    try:
        if name == "search_docs":
            res = corpus.search_docs(str(args.get("query", "")), int(args.get("k", 4)))
            return json.dumps({"results": res}, ensure_ascii=False), False
        if name == "read_chunk":
            res = corpus.read_chunk(
                str(args.get("doc_id", "")),
                int(args.get("start", 0)),
                int(args.get("end", 2000)),
            )
            return json.dumps(res, ensure_ascii=False), False
        if name == "calc":
            return json.dumps({"result": safe_calc(str(args.get("expr", "")))}), False
        return json.dumps({"error": f"Unbekanntes Tool: {name}"}), True
    except Exception as exc:
        return json.dumps({"error": f"{type(exc).__name__}: {exc}"}), True


def run_micro_harness_item(
    *,
    client: Any,
    model: str,
    question: str,
    corpus: LocalDocCorpus,
    max_turns: int = 6,
    max_tokens_per_turn: int = 1024,
    temperature: float = 0.0,
) -> dict[str, Any]:
    """Führt eine einzelne Offline-QA-Aufgabe im pi-Style Micro-Harness aus."""
    doc_index_hint = ", ".join(f"{did} ({d['title'][:40]})" for did, d in list(corpus.docs_by_id.items())[:12])
    messages: list[dict[str, Any]] = [
        {"role": "system", "content": SYSTEM_PROMPT_PI_QA},
        {
            "role": "user",
            "content": (
                f"Available corpus documents ({len(corpus.docs_by_id)}): {doc_index_hint}\n\n"
                f"Question:\n{question}"
            ),
        },
    ]

    t0 = time.perf_counter()
    first_answer_ms: float | None = None
    turns = 0
    tool_calls_count = 0
    tool_errors = 0
    total_prompt_tokens = 0
    total_completion_tokens = 0
    final_answer = ""
    err_msg: str | None = None

    try:
        for turn in range(1, max_turns + 1):
            turns = turn
            is_last = turn == max_turns
            req: dict[str, Any] = {
                "model": model,
                "messages": messages,
                "max_tokens": max_tokens_per_turn,
                "temperature": temperature,
            }
            if not is_last:
                req["tools"] = OPENAI_TOOLS
                req["tool_choice"] = "auto"

            resp = client.chat.completions.create(**req)
            usage = getattr(resp, "usage", None)
            if usage:
                total_prompt_tokens += int(getattr(usage, "prompt_tokens", 0) or 0)
                total_completion_tokens += int(getattr(usage, "completion_tokens", 0) or 0)

            msg = resp.choices[0].message
            native_calls = getattr(msg, "tool_calls", None) or []
            content = (getattr(msg, "content", None) or "").strip()

            if native_calls and not is_last:
                messages.append(
                    {
                        "role": "assistant",
                        "content": content or "",
                        "tool_calls": [
                            {
                                "id": tc.id,
                                "type": "function",
                                "function": {"name": tc.function.name, "arguments": tc.function.arguments},
                            }
                            for tc in native_calls
                        ],
                    }
                )
                for tc in native_calls:
                    tool_calls_count += 1
                    try:
                        parsed_args = json.loads(tc.function.arguments or "{}")
                    except json.JSONDecodeError:
                        parsed_args = {}
                    out_json, is_err = execute_tool(corpus, tc.function.name, parsed_args)
                    if is_err:
                        tool_errors += 1
                    messages.append({"role": "tool", "tool_call_id": tc.id, "content": out_json})
                continue

            if not is_last:
                fb = parse_fallback_tool_call(content)
                if fb is not None:
                    tool_calls_count += 1
                    out_json, is_err = execute_tool(corpus, fb["name"], fb["arguments"])
                    if is_err:
                        tool_errors += 1
                    messages.append({"role": "assistant", "content": content})
                    messages.append({"role": "user", "content": f"Tool result ({fb['name']}): {out_json}"})
                    continue

            final_answer = content
            first_answer_ms = round((time.perf_counter() - t0) * 1000.0, 1)
            break
    except Exception as exc:
        err_msg = f"{type(exc).__name__}: {exc}"

    return {
        "lane": "lane2_pi_micro_harness",
        "turns": turns,
        "tool_calls": tool_calls_count,
        "tool_errors": tool_errors,
        "total_prompt_tokens": total_prompt_tokens,
        "completion_tokens": total_completion_tokens,
        "first_answer_ms": first_answer_ms,
        "total_latency_ms": round((time.perf_counter() - t0) * 1000.0, 1),
        "response_text": final_answer,
        "error": err_msg,
    }
