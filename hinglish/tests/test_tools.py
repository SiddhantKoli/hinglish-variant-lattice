import os
import sys
import tempfile

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
from evaluate_queries import evaluate
from hinglish_search import BM25Index, parse_query
from live_index import LiveIndex

DOCS = ["gaana accha hai", "song accha hai", "school jana kal"]


def test_stopwords_and_synonyms():
    index = BM25Index(DOCS, "variant", 4, stopwords={"hai"},
                      synonyms={"gana": ["song"]})
    assert [r["doc_id"] for r in index.search_explain("gana hai")] == [0, 1]
    assert index.explain_query("gana hai")["stopwords_ignored"] == ["hai"]


def test_field_terms_and_live_filter():
    assert parse_query("gana tag:music")["field_terms"] == {"tag": ["music"]}
    index = LiveIndex(DOCS)
    index.set_metadata(0, {"tag": "music"})
    assert [r["doc_id"] for r in index.search_query("gana tag:music")] == [0]
    assert index.search_query("gana tag:edu") == []


def test_compare_modes_and_evaluate():
    index = BM25Index(DOCS, "variant", 4)
    modes = index.compare_modes("gana")
    assert modes["plain"] == [] and modes["variant"][0]["doc_id"] == 0
    scores = evaluate()
    assert scores["recall_at_k"] == 1.0 and scores["mrr"] > 0.5


def test_saved_searches_group_export_health_backup():
    index = LiveIndex(DOCS)
    index.set_metadata(0, {"tag": "music"})
    index.save_search("music", "gana tag:music")
    assert index.run_saved_search("music")[0]["doc_id"] == 0
    assert index.list_saved_searches() == {"music": "gana tag:music"}
    groups = index.group_results(index.search_explain("gana", 3), "tag")
    assert groups[0]["value"] == "music"
    assert "rank,doc_id,score,document" in index.export_results_csv(
        index.search_explain("gana"))
    assert index.health_report()["integrity_ok"]
    with tempfile.TemporaryDirectory() as folder:
        path = os.path.join(folder, "backup.gz")
        index.backup(path)
        assert LiveIndex.load_backup(path).documents() == index.documents()
