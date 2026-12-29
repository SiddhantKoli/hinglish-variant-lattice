import os
import sys

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
from hinglish_search import BM25Index, QueryVariantIndex, tokenize
from live_index import LiveIndex

DOCS = [
    "gaana accha hai, phir se sunao",
    "accha gaana hai",
    "kal school jana hai",
    "school kal jana hai",
    "wo nhi aya aaj",
    "nahi aya wo kal",
    "hai hai hai",
]


def brute_force(index, phrase, max_gap=0, min_probability=0.3):
    """Old path: scan every document's tokens directly."""
    terms = tokenize(phrase)
    found = {}
    for doc_id in range(index.N):
        occurrence = index._phrase_occurrence(
            doc_id, terms, max_gap, min_probability)
        if occurrence is not None:
            found[doc_id] = occurrence
    return found


def test_positional_matches_brute_force_all_modes():
    phrases = ["gana acha", "school jana", "nahi aya", "hai hai",
               "ghar jana", "kal"]
    for mode in ("plain", "variant", "normalize"):
        index = BM25Index(DOCS, mode, 4)
        for phrase in phrases:
            for max_gap in (0, 1):
                assert index._phrase_matches(
                    tokenize(phrase), max_gap, 0.3) == brute_force(
                        index, phrase, max_gap), (mode, phrase, max_gap)


def test_positional_matches_brute_force_query_mode():
    # Query-time lattice only: doc token nhi must still be found by
    # the phrase term nahi, via vocabulary matching + positions.
    index = QueryVariantIndex(DOCS, 4)
    for phrase in ("nahi aya", "gana acha", "school jana"):
        assert index._phrase_matches(
            tokenize(phrase), 0, 0.3) == brute_force(index, phrase)


def test_positions_store_one_entry_per_token():
    index = BM25Index(DOCS, "variant", 4)
    total_tokens = sum(len(tokenize(doc)) for doc in DOCS)
    assert index.position_entries == total_tokens
    assert index.stats()["positional_entries"] == total_tokens
    assert index.positions["hai"][6] == [0, 1, 2]


def test_phrase_search_checks_candidates_only():
    docs = ["kal school jana hai"] + [
        f"baarish me chhata lena number{i}" for i in range(50)]
    index = BM25Index(docs, "variant", 4)
    results = index.search_phrase("school jana")
    assert [r["doc_id"] for r in results] == [0]
    scan = index.phrase_scan_stats()
    assert scan["documents_total"] == 51
    assert scan["documents_checked"] == 1
    assert scan["documents_matched"] == 1


def test_zero_result_phrase_still_reports_scan():
    index = BM25Index(DOCS, "variant", 4)
    assert index.search_phrase("ghar jana") == []
    scan = index.phrase_scan_stats()
    assert scan["documents_checked"] == 0
    assert scan["documents_matched"] == 0
    assert scan["vocabulary_checked"] > 0


def test_plain_mode_positions_stay_exact():
    index = BM25Index(DOCS, "plain", 4)
    assert index.search_phrase("gana acha") == []
    assert [r["doc_id"] for r in index.search_phrase("gaana accha")] == [0]


def test_search_query_uses_positional_candidates():
    index = BM25Index(DOCS, "variant", 4)
    results = index.search_query('"school jana" kal')
    assert [r["doc_id"] for r in results] == [2]
    # Both school documents are candidates; word order rejects one.
    assert index.phrase_scan_stats()["documents_checked"] == 2
    assert index.phrase_scan_stats()["documents_matched"] == 1


def test_live_index_phrase_scan_stats_and_stable_ids():
    index = LiveIndex(DOCS, mode="variant", budget=4)
    index.remove_document(0)
    results = index.search_phrase("school jana")
    assert [r["doc_id"] for r in results] == [2]
    scan = index.phrase_scan_stats()
    assert scan["documents_total"] == len(DOCS) - 1
    assert scan["documents_checked"] == 2
    assert scan["documents_matched"] == 1


def test_phrase_scan_stats_none_before_any_phrase():
    assert BM25Index(DOCS, "variant", 4).phrase_scan_stats() is None
