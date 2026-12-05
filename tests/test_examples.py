"""Starter tests. Copy one, change it, and write yours BEFORE asking your agent for code.

Run just this file:  pytest -q tests/test_examples.py
"""
import pytest

from retrieval.metrics import evaluate, load_queries
from retrieval.text import tok_stem, tok_words


# 1. Unit test: check one small function on one input.
def test_words_tokenizer_handles_bangla_digits_and_punctuation():
    assert tok_words("১৫ ডিসেম্বর,") == ["15", "ডিসেম্বর"]
    assert tok_stem("পরীক্ষার") == ["পরীক্ষা"]


# 2. Behaviour test: one question must find one notice near the top.
def test_banglish_midterm_question_finds_the_revised_notice(retriever):
    top3 = [h["doc_id"] for h in retriever.search("CSE 4115 midterm kobe", user_role="student", k=3)]
    assert "IIT-2026-117" in top3


# 3. Slice gate: one type of question must not get worse than a number you choose.
#    Remove the skip line and set MIN to protect a slice you improved.
def test_bangla_slice_does_not_get_worse(retriever):
    MIN = 0.90
    bangla = [q for q in load_queries("visible.jsonl") if q["slice"] == "bangla"]
    assert evaluate(retriever, bangla, k=10).recall >= MIN


# ---------------------------------------------------------------------------
# My own tests (written BEFORE I put the final choices into config.yaml)
# ---------------------------------------------------------------------------

# 4. Behaviour test for D1 (tokenizer).
#    Notice IIT-2026-115 writes its deadline in Bangla digits ("৯ ডিসেম্বর ২০২৬").
#    A student types the date with normal digits. With the baseline `split` tokenizer
#    "9" and "৯" are different words, so the notice is not found at all.
#    With `words` / `stem` the Bangla digits become ASCII and it is found.
def test_english_date_finds_notice_written_with_bangla_digits(retriever):
    top5 = [h["doc_id"] for h in retriever.search("registration until 9 December 2026", user_role="student", k=5)]
    assert "IIT-2026-115" in top5


# 5. Behaviour test for D2 (chunking).
#    Notice IIT-2026-115 has two numbered sections ("১. নিবন্ধন" and "২. প্রয়োজনীয় কাগজ").
#    With chunker=whole it is one chunk, with chunker=heading it is two.
def test_heading_chunker_splits_the_registration_notice_into_its_two_sections(retriever):
    chunks = [c for c in retriever.chunks if c["doc_id"] == "IIT-2026-115"]
    assert len(chunks) == 2
