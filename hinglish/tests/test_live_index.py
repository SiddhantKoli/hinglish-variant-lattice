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


