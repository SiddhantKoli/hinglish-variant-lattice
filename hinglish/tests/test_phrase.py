import os
import sys

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
from hinglish_search import BM25Index, parse_query
from live_index import LiveIndex

DOCS = [
    "gaana accha hai, phir se sunao",
    "accha gaana hai",
    "kal school jana hai",
    "school kal jana hai",
]


def test_phrase_allows_spelling_variants():
    results = BM25Index(DOCS, "variant", 4).search_phrase("gana acha")
    assert [r["doc_id"] for r in results] == [0]
    assert results[0]["span"] == {
        "start": 0, "end": 1, "span_length": 2, "gap_words": 0}
    assert [m["document_token"] for m in results[0]["matches"]] == [
        "gaana", "accha"]
    assert abs(results[0]["phrase_probability"] - 0.855) < 1e-9
    assert results[0]["highlighted_document"].startswith(
        "**gaana** **accha** hai")


def test_phrase_word_order_matters():
    index = BM25Index(DOCS, "variant", 4)
    assert [r["doc_id"] for r in index.search_phrase("school jana")] == [2]
    assert [r["doc_id"] for r in index.search_phrase("jana school")] == []


def test_phrase_max_gap():
    index = BM25Index(DOCS, "variant", 4)
    assert index.search_phrase("school jana", max_gap=0)[0]["doc_id"] == 2
    widened = index.search_phrase("school jana", max_gap=1)
    assert {r["doc_id"] for r in widened} == {2, 3}
    gapped = [r for r in widened if r["doc_id"] == 3][0]
    assert gapped["span"]["gap_words"] == 1


def test_phrase_plain_mode_is_exact_only():
    index = BM25Index(DOCS, "plain")
    assert index.search_phrase("gana acha") == []
    assert [r["doc_id"] for r in index.search_phrase("gaana accha")] == [0]


def test_phrase_repeated_words_pick_tightest_span():
    index = BM25Index(["hai hai hai", "hai kal hai"], "plain")
    result = index.search_phrase("hai hai")[0]
    assert result["doc_id"] == 0
    assert result["span"]["start"] == 0 and result["span"]["end"] == 1


def test_phrase_highlight_only_marks_the_span():
    index = BM25Index(["gaana suna, gaana accha hai"], "variant", 4)
    result = index.search_phrase("gana acha")[0]
    assert result["highlighted_document"] == (
        "gaana suna, **gaana** **accha** hai")


