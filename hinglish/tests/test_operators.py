import os
import sys

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
from hinglish_search import BM25Index, parse_query
from live_index import LiveIndex

DOCS = ["gaana accha hai", "gaana phone hai", "school jana kal"]


def test_parse_operators():
    parsed = parse_query('gana +accha -phone scho* "kal jana"')
    assert parsed["terms"] == ["gana"]
    assert parsed["required_terms"] == ["accha"]
    assert parsed["excluded_terms"] == ["phone"]
    assert parsed["wildcard_terms"] == ["scho"]
    assert parsed["phrases"] == [["kal", "jana"]]


def test_required_and_excluded_terms_variant_aware():
    index = BM25Index(DOCS, "variant", 4)
    assert [r["doc_id"] for r in
            index.search_query("gana +accha -phone")] == [0]
    # Excluding a respelling excludes the document spelling too.
    assert [r["doc_id"] for r in index.search_query("gana -acha")] == [1]
    assert [r["doc_id"] for r in index.search_query("-phone")] == [0, 2]


def test_wildcard_expands_to_document_words():
    index = BM25Index(DOCS, "variant", 4)
    results = index.search_query("scho*")
    assert [r["doc_id"] for r in results] == [2]
    assert results[0]["wildcard_expansions"] == ["school"]
    assert index.search_query("zzzz*") == []


def test_snippet_and_facets():
    index = BM25Index(
        ["ek do teen chaar paanch gaana accha hai nau das",
         "gaana sunao hai"], "variant", 4)
    assert index.make_snippet(0, [5, 6], window=2) == \
        "... chaar paanch **gaana** **accha** hai ..."
    facets = index.facets(index.search_explain("gana", 2))
    by_term = {f["term"]: f["documents"] for f in facets}
    assert by_term["gaana"] == 2 and by_term["hai"] == 2


def test_live_duplicates_batch_remove_and_csv():
    index = LiveIndex(DOCS + ["Gaana, accha hai!"])
    pairs = index.find_duplicates()
    assert pairs[0]["doc_ids"] == [0, 3] and pairs[0]["exact"]
    try:
        index.remove_documents([1, 99])
        raise AssertionError("expected KeyError")
    except KeyError:
        pass
    assert len(index) == 4  # failed batch removed nothing
    assert index.remove_documents([1, 2]) == [DOCS[1], DOCS[2]]
    index.search("zzzzqqqq")
    csv_text = index.export_query_log_csv()
    assert "query,results,zero_result" in csv_text
    assert "zzzzqqqq,0,true" in csv_text


def test_live_snippet_and_facets_stable_ids():
    index = LiveIndex(DOCS)
    index.remove_document(0)
    assert index.make_snippet(2, [0], window=1) == "**school** jana ..."
    facets = index.facets(index.search_explain("school"))
    assert {f["term"] for f in facets} >= {"school", "jana"}
