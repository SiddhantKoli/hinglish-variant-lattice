import os
import sys
import tempfile

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
from live_index import LiveIndex

DOCS = ["gaana accha hai", "baarish me chhata lena", "wo nhi aya"]


def test_add_and_search_stable_id():
    index = LiveIndex(DOCS)
    new_id = index.add_document("mujhe chaiye ek accha phone")
    assert new_id == 3
    assert index.search("chaiye phone", 1) == [3]
    assert len(index) == 4 and 3 in index


def test_remove_never_reuses_id():
    index = LiveIndex(DOCS)
    assert index.remove_document(1) == DOCS[1]
    assert index.search("baarish chhata") == []
    # The next add must not recycle id 1.
    assert index.add_document("baarish phir aayi") == 3
    assert index.search("baarish", 1) == [3]


def test_update_keeps_id_and_changes_results():
    index = LiveIndex(DOCS)
    index.update_document(2, "wo kal pakka aayega")
    assert index.get_document(2) == "wo kal pakka aayega"
    assert index.search("pakka aayega", 1) == [2]
    assert index.search("nhi aya") == []


def test_missing_id_and_bad_text_rejected():
    index = LiveIndex(DOCS)
    for call in (lambda: index.remove_document(99),
                 lambda: index.update_document(99, "x"),
                 lambda: index.get_document(99)):
        try:
            call()
            raise AssertionError("expected KeyError")
        except KeyError:
            pass
    for bad in ("", "   ", None, 42):
        try:
            index.add_document(bad)
            raise AssertionError("expected ValueError")
        except ValueError:
            pass


def test_explain_uses_stable_ids_after_removal():
    index = LiveIndex(DOCS)
    index.remove_document(0)
    results = index.search_explain("nhi aya")
    assert results and results[0]["doc_id"] == 2
    assert results[0]["document"] == DOCS[2]


def test_save_load_round_trip():
    index = LiveIndex(DOCS, mode="variant", budget=4)
    index.remove_document(1)
    index.add_document("kal school jana hai")
    index.search("gaana")
    index.search("zzzzqqqq")
    path = os.path.join(tempfile.mkdtemp(), "live.json")
    index.save(path)
    loaded = LiveIndex.load(path)
    assert loaded.documents() == index.documents()
    assert loaded.search("gaana accha", 1) == [0]
    assert loaded.add_document("naya document hai") == 4
    assert loaded.query_stats()["queries"] >= 2


def test_query_stats_zero_results():
    index = LiveIndex(DOCS)
    index.search("gaana")
    index.search("zzzzqqqq")
    index.search("zzzzqqqq")
    stats = index.query_stats()
    assert stats["queries"] == 3
    assert stats["zero_result_queries"] == 2
    assert stats["zero_result_list"] == ["zzzzqqqq"]
    assert abs(stats["zero_result_rate"] - 2 / 3) < 1e-9
    index.clear_query_log()
    assert index.query_stats()["queries"] == 0


def test_suggestions_rescue_with_stable_ids():
    index = LiveIndex(["baarish me chhata lena"], mode="plain")
    out = index.search_with_suggestions("barish chata")
    assert out["corrected_results"]
    assert out["corrected_results"][0]["doc_id"] == 0


def test_empty_index_and_stats():
    index = LiveIndex()
    assert len(index) == 0 and index.search("gaana") == []
    stats = index.stats()
    assert stats["live_documents"] == 0 and stats["next_id"] == 0
    assert index.add_documents(DOCS) == [0, 1, 2]
    assert index.stats()["live_documents"] == 3
