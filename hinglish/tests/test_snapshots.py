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


def test_transaction_rolls_back_on_error():
    index = LiveIndex(DOCS)
    try:
        with index.transaction():
            index.add_document("yeh nahi bachega")
            index.remove_document(99)
        raise AssertionError("expected KeyError")
    except KeyError:
        pass
    assert len(index) == 3
    assert index.search("bachega") == []
    ops = [entry["op"] for entry in index.change_log()]
    assert ops[-1] == "transaction_rollback"


def test_transaction_is_one_undo_step():
    index = LiveIndex(DOCS)
    with index.transaction():
        index.add_document("andar wala document")
        index.update_document(2, "wo kal aayega")
        with index.transaction():        # nested joins the outer one
            index.remove_document(1)
    assert len(index) == 3 and 1 not in index
    assert index.undo() is True
    assert index.documents() == list(enumerate(DOCS))


def test_apply_operations_atomic():
    index = LiveIndex(DOCS)
    results = index.apply_operations([
        {"op": "add", "text": "naya document hai",
         "metadata": {"tag": "new"}},
        {"op": "update", "id": 2, "text": "wo kal pakka aayega"},
        {"op": "remove", "id": 1},
        {"op": "set_metadata", "id": 0, "metadata": {"tag": "song"}},
    ])
    assert results[0] == 3 and results[2] == DOCS[1]
    assert index.get_metadata(3) == {"tag": "new"}
    assert index.get_metadata(0) == {"tag": "song"}
    try:
        index.apply_operations([
            {"op": "add", "text": "yeh bhi nahi bachega"},
            {"op": "explode"},
        ])
        raise AssertionError("expected ValueError")
    except ValueError:
        pass
    assert index.search("bachega") == [] and len(index) == 3


def test_import_jsonl_bad_line_imports_nothing():
    index = LiveIndex(DOCS)
    try:
        index.import_jsonl('{"text": "theek hai"}\n{"text": ""}\n')
        raise AssertionError("expected ValueError")
    except ValueError:
        pass
    assert len(index) == 3
    ids = index.import_jsonl('"plain string doc"\n{"text": "dusra doc"}\n')
    assert ids == [3, 4]
    assert index.undo() is True and len(index) == 3


def test_verify_and_repair():
    index = LiveIndex(DOCS)
    assert index.verify_integrity()["ok"] is True
    index._metadata[99] = {"tag": "orphan"}   # simulate corruption
    index._next_id = 1                        # would reuse live ids
    report = index.verify_integrity()
    assert report["ok"] is False and len(report["issues"]) == 2
    fixed = index.repair()
    assert fixed["ok"] is True and len(fixed["actions"]) == 2
    assert index.add_document("repair ke baad") == 3


def test_clone_is_independent():
    index = LiveIndex(DOCS)
    index.snapshot("original")
    twin = index.clone()
    twin.remove_document(0)
    twin.add_document("sirf twin me hai")
    assert len(index) == 3 and index.search("gaana", 1) == [0]
    assert twin.list_snapshots()[0]["name"] == "original"
    assert twin.search("twin", 1) != []


def test_export_import_snapshot_between_indexes():
    index = LiveIndex(DOCS)
    index.snapshot("shared")
    payload = json.loads(json.dumps(index.export_snapshot("shared")))
    other = LiveIndex(["alag document hai"])
    assert other.import_snapshot(payload)["documents"] == 3
    other.restore_snapshot("shared")
    assert other.documents() == list(enumerate(DOCS))
    bad = {"version": 1, "name": "bad",
           "state": {"documents": [{"id": 0, "text": "x"},
                                   {"id": 0, "text": "y"}],
                     "next_id": 1}}
    try:
        other.import_snapshot(bad)
        raise AssertionError("expected ValueError")
    except ValueError:
        pass


def test_save_load_keeps_snapshots_and_change_log():
    index = LiveIndex(DOCS)
    index.snapshot("saved-point")
    index.add_document("save ke baad wala")
    path = os.path.join(tempfile.mkdtemp(), "live.json")
    index.save(path)
    loaded = LiveIndex.load(path)
    assert loaded.list_snapshots()[0]["name"] == "saved-point"
    assert loaded.change_log() == index.change_log()
    assert not loaded.can_undo            # undo is session-only
    loaded.restore_snapshot("saved-point")
    assert loaded.documents() == list(enumerate(DOCS))


def test_tampered_save_is_rejected():
    index = LiveIndex(DOCS)
    path = os.path.join(tempfile.mkdtemp(), "live.json")
    index.save(path)
    with open(path, encoding="utf-8") as handle:
        payload = json.load(handle)
    payload["documents"][0]["text"] = "chupke se badla hua"
    with open(path, "w", encoding="utf-8") as handle:
        json.dump(payload, handle)
    try:
        LiveIndex.load(path)
        raise AssertionError("expected ValueError")
    except ValueError as exc:
        assert "checksum" in str(exc)


def test_change_log_and_stats():
    index = LiveIndex(DOCS)
    index.add_document("ek naya document")
    index.snapshot("point")
    log = index.change_log()
    assert [entry["op"] for entry in log] == ["add", "snapshot"]
    assert log[0]["seq"] == 1 and log[0]["doc_ids"] == [3]
    stats = index.stats()
    assert stats["snapshots"] == 1 and stats["changes_logged"] == 2
    assert stats["undo_depth"] == 1
    assert index.clear_history() == 1 and not index.can_undo
    index.clear_change_log()
    assert index.change_log() == []


def test_live_search_pagination_passes_through():
    # Regression: the demo passed offset= to LiveIndex.search_explain,
    # which did not accept it, so plain --live queries crashed.
    index = LiveIndex(DOCS + ["accha gaana phir sunao"])
    page = index.search_explain("gaana", k=1, offset=1)
    assert page and page[0]["rank"] == 2
    results = index.search_query("gana +accha", k=1, offset=1)
    assert results and results[0]["rank"] == 2
