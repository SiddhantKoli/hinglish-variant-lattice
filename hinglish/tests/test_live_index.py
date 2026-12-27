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


