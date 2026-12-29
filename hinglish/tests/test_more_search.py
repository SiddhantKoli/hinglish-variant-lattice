import os
import sys

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
from hinglish_search import BM25Index, parse_query
from live_index import LiveIndex

DOCS = ["gaana bahut accha hai", "khana accha hai",
        "school jana kal", "gaana sunao"]


def test_near_and_window():
    index = BM25Index(DOCS, "variant", 4)
    near = index.search_near("gana", "acha", distance=3)
    assert near[0]["doc_id"] == 0 and near[0]["distance"] == 2
    assert index.search_near("gana", "acha", distance=1) == []
    window = index.search_window("gana acha", window=3)
    assert [r["doc_id"] for r in window] == [0]


def test_fuzzy_or_and_boost():
    index = BM25Index(DOCS, "variant", 4)
    assert [r["doc_id"] for r in index.search_query("~scool")] == [2]
    assert {r["doc_id"] for r in index.search_query("gana|khana")} == {0, 1, 3}
    plain = index.search_query("accha")
    boosted = index.search_query("accha^3")
    assert boosted[0]["score"] > plain[0]["score"]
    parsed = parse_query("~scool gana|khana accha^3")
    assert parsed["fuzzy_terms"] == ["scool"]
    assert parsed["or_groups"] == [["gana", "khana"]]
    assert parsed["boosts"] == {"accha": 3.0}


def test_pagination_length_term_stats_expansion():
    index = BM25Index(DOCS, "variant", 4)
    page = index.search_explain("gana", k=1, offset=1)
    assert page and page[0]["rank"] == 2
    assert [r["doc_id"] for r in
            index.search_query("gana", max_words=2)] == [3]
    stats = index.term_stats("gaana")
    assert stats["documents_containing"] == 2
    assert index.expand_query("gana")
    assert index.cooccurrence(limit=1)[0]["documents"] >= 2


def test_live_metadata_jsonl_diff_history_rescue():
    index = LiveIndex(DOCS)
    index.set_metadata(0, {"tag": "music"})
    results = index.filter_by_metadata(
        index.search_explain("gana", 4), tag="music")
    assert [r["doc_id"] for r in results] == [0]
    exported = index.export_jsonl()
    clone = LiveIndex()
    assert clone.import_jsonl(exported) == [0, 1, 2, 3]
    assert clone.get_metadata(0) == {"tag": "music"}
    clone.update_document(1, "khana bahut accha hai")
    assert index.diff(clone)["changed"] == [1]
    index.search("gana")
    assert index.history_suggestions("ga") == ["gana"]
    assert index.search_near("gana", "acha")[0]["doc_id"] == 0
    assert index.vacuum()["documents"] == 4
