import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))

from evaluate_hard_qa import extract_mcq_label, score_mcq_records
from micro_qa_harness import (
    SYSTEM_PROMPT_PI_QA,
    LocalDocCorpus,
    execute_tool,
    parse_fallback_tool_call,
    safe_calc,
)


def test_system_prompt_is_minimal_pi_style():
    words = SYSTEM_PROMPT_PI_QA.split()
    assert 40 <= len(words) <= 180


def test_safe_calc_arithmetic_and_security():
    assert safe_calc("(1250 - 1000) / 1000 * 100") == "25"
    assert safe_calc("2 ** 10") == "1024"
    with pytest.raises(ValueError):
        safe_calc("__import__('os').system('echo hi')")
    with pytest.raises(ValueError):
        safe_calc("exec('1+1')")
    with pytest.raises(ValueError):
        safe_calc("(1).__class__")
    with pytest.raises(ValueError):
        safe_calc("2 ** 10000")


def test_bm25_search_and_bounded_read_chunk():
    corpus = LocalDocCorpus(
        [
            {"doc_id": "d1", "title": "Leasingvertrag", "text": "Die Kündigungsfrist beträgt sechs Monate zum Quartalsende. " * 60},
            {"doc_id": "d2", "title": "Quartalsbericht", "text": "Der Umsatz stieg auf 42,5 Millionen Euro im Jahr 2025."},
        ],
        chunk_chars=400,
        overlap=50,
    )
    hits = corpus.search_docs("Kündigungsfrist Quartalsende", k=2)
    assert hits and hits[0]["doc_id"] == "d1"

    chunk = corpus.read_chunk("d1", start=0, end=99999)
    assert len(chunk["text"]) <= 2400

    res_json, is_err = execute_tool(corpus, "calc", {"expr": "42.5 * 2"})
    assert not is_err
    assert '"85"' in res_json


def test_parse_fallback_tool_call():
    raw = 'Ich suche zuerst im Vertrag.\n{"name": "search_docs", "arguments": {"query": "liability cap", "k": 3}}'
    call = parse_fallback_tool_call(raw)
    assert call is not None
    assert call["name"] == "search_docs"
    assert call["arguments"]["k"] == 3
    assert parse_fallback_tool_call('{"name": "bash", "arguments": {"cmd": "ls"}}') is None


def test_extract_mcq_label_and_scoring():
    assert extract_mcq_label("Let's think step by step.\nANSWER: C", {"A", "B", "C", "D"}) == "C"
    assert extract_mcq_label("The final answer is (J).", set("ABCDEFGHIJ")) == "J"
    assert extract_mcq_label("D) 42", {"A", "B", "C", "D"}) == "D"
    scored = score_mcq_records(
        [
            {"eval_type": "mcq_exact", "task_group": "longbench_v2", "choices": {"A": "1", "B": "2"}, "gold_label": "B", "response_text": "ANSWER: B"},
            {"eval_type": "mcq_exact", "task_group": "mmlu_pro", "choices": {"A": "1", "B": "2", "C": "3"}, "gold_label": "A", "response_text": "ANSWER: C"},
        ]
    )
    assert scored["mcq_n"] == 2
    assert scored["mcq_acc_pct"] == 50.0
