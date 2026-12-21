import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))

from build_hard_qa_suite import (
    _parse_avemio_row,
    extract_frames_wiki_urls,
    extract_wiki_title,
    filter_short2k_items,
    format_mcq_choices,
    is_coding_longbench_row,
    is_coding_mmlu_pro_row,
)


def test_longbench_coding_filter():
    assert is_coding_longbench_row({"domain": "Code Repository Understanding", "sub_domain": "Repo QA"})
    assert is_coding_longbench_row({"domain": "Single-Document QA", "sub_domain": "Software debugging"})
    assert not is_coding_longbench_row({"domain": "Single-Document QA", "sub_domain": "Legal"})
    assert not is_coding_longbench_row({"domain": "Multi-Document QA", "sub_domain": "Financial"})


def test_mmlu_pro_coding_filter():
    assert is_coding_mmlu_pro_row({"category": "computer science", "src": "mmlu"})
    assert is_coding_mmlu_pro_row({"category": "engineering", "src": "leetcode_hard"})
    assert not is_coding_mmlu_pro_row({"category": "law", "src": "ori_mmlu"})
    assert not is_coding_mmlu_pro_row({"category": "business", "src": "theoremQA"})


def test_format_mcq_choices():
    choices, block = format_mcq_choices(["Alpha", "Beta", "Gamma"])
    assert choices == {"A": "Alpha", "B": "Beta", "C": "Gamma"}
    assert "B) Beta" in block


def test_extract_frames_wiki_urls_and_title():
    row = {
        "wikipedia_link_1": "https://en.wikipedia.org/wiki/Leuphana_University_of_L%C3%BCneburg#History",
        "wikipedia_link_2": "https://en.wikipedia.org/wiki/Ada_Lovelace",
        "wiki_links": "['https://en.wikipedia.org/wiki/Ada_Lovelace', 'https://en.wikipedia.org/wiki/Alan_Turing']",
    }
    urls = extract_frames_wiki_urls(row)
    assert len(urls) == 3
    assert extract_wiki_title(urls[0]) == "Leuphana University of Lüneburg"
    assert extract_wiki_title("https://example.com/not_wiki") is None


def test_filter_short2k_items_strict_cap():
    items = [
        {"task_group": "musique", "prompt_tokens_est": 800},
        {"task_group": "musique", "prompt_tokens_est": 1600},
        {"task_group": "musique", "prompt_tokens_est": 1601},
        {"task_group": "cuad", "prompt_tokens_est": 12000},
    ]
    out = filter_short2k_items(items, max_prompt_tokens=1600)
    assert len(out) == 2
    assert all(x["prompt_tokens_est"] <= 1600 for x in out)


def test_parse_avemio_row_instruction_chosen_schema():
    sys_p, ctx, q, ans = _parse_avemio_row({
        "System": "Antworte anhand des Kontexts.",
        "Instruction": "- Frage 1?\nKontext:\n'context': [{'id': 1, 'source': 'Text'}]",
        "Chosen": "**Frage 1?**\nAntwort [[0]]",
    })
    assert sys_p == "Antworte anhand des Kontexts."
    assert "Frage 1?" in q
    assert "'context':" in ctx
    assert "Antwort [[0]]" in ans
