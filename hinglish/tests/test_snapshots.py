import json
import os
import sys
import tempfile

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
from live_index import LiveIndex

DOCS = ["gaana accha hai", "baarish me chhata lena", "wo nhi aya"]


def test_snapshot_restore_rolls_documents_back():
    index = LiveIndex(DOCS)
    summary = index.snapshot("before-cleanup")
    assert summary == {"name": "before-cleanup", "documents": 3,
                       "next_id": 3, "replaced": False}
    index.remove_document(0)
    index.add_document("bilkul naya document")
    assert len(index) == 3 and index.search("gaana") == []
    index.restore_snapshot("before-cleanup")
    assert index.documents() == list(enumerate(DOCS))
    assert index.search("gana acha", 1) == [0]


def test_snapshot_replace_and_missing_names():
    index = LiveIndex(DOCS)
    index.snapshot("point")
    index.add_document("ek aur document hai")
    assert index.snapshot("point")["replaced"] is True
    assert index.list_snapshots() == [
        {"name": "point", "documents": 4, "next_id": 4}]
    for call in (lambda: index.restore_snapshot("nope"),
                 lambda: index.delete_snapshot("nope"),
                 lambda: index.export_snapshot("nope")):
        try:
            call()
            raise AssertionError("expected KeyError")
        except KeyError:
            pass
    try:
        index.snapshot("  ")
        raise AssertionError("expected ValueError")
    except ValueError:
        pass
    assert index.delete_snapshot("point") == "point"
    assert index.list_snapshots() == []


def test_undo_redo_round_trip():
    index = LiveIndex(DOCS)
    assert not index.can_undo and index.undo() is False
    new_id = index.add_document("kal school jana hai")
    index.remove_document(1)
    assert index.undo() is True          # baarish doc is back
    assert 1 in index and new_id in index
    assert index.undo() is True          # added doc is gone
    assert new_id not in index and len(index) == 3
    assert index.can_redo and index.redo() is True
    assert new_id in index
    # A fresh change after undo clears the redo path.
    assert index.undo() is True
    index.add_document("dusra document hai")
    assert not index.can_redo and index.redo() is False


def test_undo_restores_metadata_and_next_id():
    index = LiveIndex(DOCS)
    index.set_metadata(0, {"tag": "song"})
    index.remove_document(0)
    assert index.get_metadata(1) == {}
    assert index.undo() is True
    assert index.get_metadata(0) == {"tag": "song"}
    added = index.add_document("naya wala document")
    assert index.undo() is True
    # next_id rolled back too, so the id is issued again cleanly.
    assert index.add_document("phir se naya") == added


def test_batch_add_is_one_undo_and_all_or_nothing():
    index = LiveIndex(DOCS)
    try:
        index.add_documents(["theek document hai", ""])
        raise AssertionError("expected ValueError")
    except ValueError:
        pass
    assert len(index) == 3               # bad text added nothing
    ids = index.add_documents(["pehla naya hai", "dusra naya hai"])
    assert ids == [3, 4]
    assert index.undo() is True          # one step removes both
    assert len(index) == 3


