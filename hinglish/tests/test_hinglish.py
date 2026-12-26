import sys; sys.path.insert(0,".")
from hinglish_search import variant_lattice, BM25Index, normalize_token
def test_budget_cap():
    for B in [1,2,4,8]: assert len(variant_lattice("nahin",B))<=B
def test_identity_first(): assert variant_lattice("accha",4)[0]==("accha",1.0)
def test_short_form(): assert ("nahi",0.95) in variant_lattice("nhi",4)
def test_normalize(): assert normalize_token("acha")=="accha"
def test_variant_finds_miss():
    docs=["gaana accha hai","thi bhai hai"]
    assert BM25Index(docs,"variant",4).search("gana acha",1)==[0]
def test_learned_variants():
    learned={"nhi":[("nahi",0.96)],"nahi":[("nhi",0.9)]}
    assert ("nahi",0.96) in variant_lattice("nhi",2,learned=learned,source="learned")
    assert variant_lattice("nhi",2,learned=learned,source="rules")[1][0]=="nahi"
    assert normalize_token("nhi",{"nhi":"nahi"})=="nahi"
def test_learned_index_finds():
    learned={"nhi":[("nahi",0.96)]}
    docs=["wo nhi aya","wo thi bhai"]
    assert BM25Index(docs,"variant",2,learned=learned).search("nahi",1)==[0]


def test_roman_filter():
    from data_strong import is_roman
    assert is_roman("mera dil kal school jany ko bilkul ni kr ra hai")
    assert not is_roman("आईपीएल 2021 के मुकाबले में आरसीबी ने राजस्थान को हरा दिया")
    assert not is_roman("short")


def test_tn_all_annotators(tmp_path=None):
    import csv, os, tempfile
    from data_strong import load_tn_all_annotators
    path = os.path.join(tempfile.mkdtemp(), "tn.csv")
    with open(path, "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["Sentences", "Annotated by: Annotator 1",
                    "Annotated by: Annotator 2", "Annotated by: Annotator 3"])
        w.writerow(["nhi aya", "nahi aaya", "nahi aya", ""])
        w.writerow(["", "x", "y", "z"])
    rows = load_tn_all_annotators(path)
    assert rows == [("nhi aya", ["nahi aaya", "nahi aya"])]


def test_merge_learned():
    from data_strong import merge_learned
    m = merge_learned({"nhi": [("nahi", 0.9)]}, {"nhi": [("nahi", 0.7), ("nahin", 0.6)]})
    assert m["nhi"][0] == ("nahi", 0.9) and ("nahin", 0.6) in m["nhi"]


def test_mine_variants_multi():
    from data_strong import mine_variants_multi
    rows = [("nhi aya", ["nahi aaya", "nahi aya"]), ("nhi aya", ["nahi aaya"])]
    learned, learned_map, stats = mine_variants_multi(rows, min_count=2)
    assert learned_map["nhi"] == "nahi"
    assert stats["annotator_versions"] == 3


def test_search_explain_names_matched_variant():
    docs = ["gaana accha hai", "thi bhai hai"]
    results = BM25Index(docs, "variant", 4).search_explain("gana acha", 2)
    assert results[0]["doc_id"] == 0
    matched = {m["query_term"]: m["matched_variant"] for m in results[0]["matches"]}
    assert matched == {"gana": "gaana", "acha": "accha"}


def test_search_explain_score_is_sum_of_matches():
    docs = ["gaana accha hai", "baarish me chhata lena"]
    for result in BM25Index(docs, "variant", 4).search_explain("gana barish", 2):
        assert abs(result["score"] - sum(m["score"] for m in result["matches"])) < 1e-9


def test_search_explain_agrees_with_search():
    docs = ["wo nhi aya", "nahi aaya wo", "thi bhai hai"]
    index = BM25Index(docs, "variant", 4)
    assert [r["doc_id"] for r in index.search_explain("nahi aya", 3)] == index.search("nahi aya", 3)


def test_search_explain_partial_match_is_visible():
    docs = ["gaana accha hai"]
    results = BM25Index(docs, "variant", 4).search_explain("gana zzzqqq", 1)
    assert [m["query_term"] for m in results[0]["matches"]] == ["gana"]


def test_search_ties_break_by_doc_id():
    docs = ["gaana hai", "gaana hai", "gaana hai"]
    assert BM25Index(docs, "plain").search("gaana", 3) == [0, 1, 2]


def test_search_explain_empty_and_zero_k():
    index = BM25Index(["gaana hai"], "variant", 4)
    assert index.search_explain("zzzqqq", 5) == []
    assert index.search_explain("gaana", 0) == []
    assert index.search("gaana", 0) == []


def test_explain_demo_format_shows_variant_trace():
    from explain_demo import build_index, format_results
    index = build_index(["gaana accha hai"], "variant", 4, 1.0)
    text = format_results("gana acha", index.search_explain("gana acha", 1))
    assert "gana -> gaana" in text and "acha -> accha" in text


def test_explain_demo_plain_mode_misses_respelling():
    from explain_demo import build_index
    docs = ["baarish me chhata lena"]
    assert build_index(docs, "plain", 4, 1.0).search("barish chata", 1) == []
    assert build_index(docs, "variant", 4, 1.0).search("barish chata", 1) == [0]
    assert build_index(docs, "query", 4, 1.0).search("barish chata", 1) == [0]


def test_explain_demo_rejects_zero_budget():
    from explain_demo import build_parser
    try:
        build_parser().parse_args(["--budget", "0"])
    except SystemExit as error:
        assert error.code == 2
    else:
        raise AssertionError("zero budget should be rejected")


def test_index_validation():
    for kwargs in ({"mode": "nope"}, {"budget": 0}, {"gamma": -1},
                   {"source": "nope"}):
        try:
            BM25Index(["gaana hai"], **kwargs)
        except ValueError:
            pass
        else:
            raise AssertionError(f"should reject {kwargs}")


def test_index_stats_blowup():
    docs = ["gaana accha hai", "baarish chhata"]
    assert BM25Index(docs, "plain").stats()["blowup"] == 1.0
    variant = BM25Index(docs, "variant", 4).stats()
    assert variant["postings"] > variant["base_postings"]
    assert variant["blowup"] > 1.0 and variant["documents"] == 2
    from hinglish_search import QueryVariantIndex
    assert QueryVariantIndex(docs, 4).stats()["blowup"] == 1.0


def test_lattice_for_query_dedupes_terms():
    index = BM25Index(["gaana hai"], "variant", 4)
    lattice = index.lattice_for_query("gana gana nhi")
    assert list(lattice) == ["gana", "nhi"]
    assert ("gaana", 0.9) in lattice["gana"]
    assert len(lattice["nhi"]) <= 4


def test_highlight_marks_indexed_form():
    index = BM25Index(["wo nhi aya, gaana suna"], "variant", 4)
    result = index.search_explain("nahi gana", 1)[0]
    assert result["highlighted_document"] == "wo **nhi** aya, **gaana** suna"


def test_coverage_unmatched_and_filter():
    index = BM25Index(["gaana hai", "gaana accha hai"], "variant", 4)
    results = index.search_explain("gana acha zzz", 2)
    assert results[0]["rank"] == 1 and results[0]["unmatched_terms"] == ["zzz"]
    assert abs(results[0]["coverage"] - 2 / 3) < 1e-9
    assert index.search("gana acha", 2, min_coverage=1.0) == [1]
    try:
        index.search_explain("gana", 1, min_coverage=1.5)
    except ValueError:
        pass
    else:
        raise AssertionError("min_coverage above 1 should be rejected")


def test_load_learned_roundtrip():
    import json, os, tempfile
    from hinglish_search import load_learned
    path = os.path.join(tempfile.mkdtemp(), "learned.json")
    with open(path, "w") as handle:
        json.dump({"learned": {"nhi": [["nahi", 0.96]]},
                   "learned_map": {"nhi": "nahi"}}, handle)
    learned, learned_map = load_learned(path)
    assert learned == {"nhi": [("nahi", 0.96)]}
    assert learned_map == {"nhi": "nahi"}
    index = BM25Index(["wo nhi aya"], "variant", 2, learned=learned,
                      source="learned")
    assert index.search("nahi", 1) == [0]


def test_explain_demo_csv():
    from explain_demo import build_index, format_csv
    index = build_index(["gaana accha hai"], "variant", 4, 1.0)
    rows = format_csv(index.search_explain("gana zzz", 1)).splitlines()
    assert rows[0].startswith("rank,doc_id,score,coverage")
    assert "gana->gaana" in rows[1] and rows[1].endswith("zzz")


def test_edit_distance():
    from hinglish_search import edit_distance
    assert edit_distance("gana", "gana") == 0
    assert edit_distance("gana", "gaana") == 1
    assert edit_distance("barish", "baarish") == 1
    assert edit_distance("nhi", "nahi") == 1
    assert edit_distance("", "hai") == 3


def test_suggest_terms_prefers_known_respelling():
    index = BM25Index(["gaana accha hai", "gana bajana hai"], "variant", 4)
    suggestions = index.suggest_terms("gana")
    assert suggestions[0]["term"] == "gaana"
    assert suggestions[0]["distance"] == 1
    assert suggestions[0]["lattice_probability"] == 0.9


def test_suggest_terms_only_real_document_words():
    index = BM25Index(["baarish me chhata lena"], "variant", 4)
    terms = [s["term"] for s in index.suggest_terms("barish", limit=5)]
    assert terms[0] == "baarish"
    assert "barish" not in terms  # never suggests the typed word itself


def test_suggest_query_corrects_only_missing_terms():
    index = BM25Index(["gaana accha hai", "baarish chhata"], "variant", 4)
    info = index.suggest_query("gana accha")
    assert info["corrected_query"] == "gaana accha"
    assert info["changed"] is True
    by_term = {t["query_term"]: t for t in info["terms"]}
    assert by_term["accha"]["in_documents"] is True
    assert by_term["gana"]["suggestions"][0]["term"] == "gaana"


def test_suggest_query_keeps_unknown_word_as_typed():
    index = BM25Index(["gaana hai"], "variant", 4)
    info = index.suggest_query("zzzqqq")
    assert info["corrected_query"] == "zzzqqq"
    assert info["changed"] is False


def test_search_with_suggestions_rescues_plain_mode_miss():
    index = BM25Index(["baarish me chhata lena", "gaana hai"], "plain")
    out = index.search_with_suggestions("barish chata")
    assert out["results"] == []
    assert out["corrected_query"] == "baarish chhata"
    assert out["rescued"] is True
    assert out["corrected_results"][0]["doc_id"] == 0


def test_search_with_suggestions_leaves_good_query_alone():
    index = BM25Index(["gaana accha hai"], "variant", 4)
    out = index.search_with_suggestions("gaana accha")
    assert out["corrected_results"] == []
    assert out["rescued"] is False
    assert out["results"][0]["coverage"] == 1.0


def test_suggest_terms_validation_and_limit():
    index = BM25Index(["gaana hai", "gaanaa hai", "ganaa hai"], "variant", 4)
    assert len(index.suggest_terms("gana", limit=1)) == 1
    for kwargs in ({"limit": 0}, {"max_distance": -1}):
        try:
            index.suggest_terms("gana", **kwargs)
        except ValueError:
            pass
        else:
            raise AssertionError(f"should reject {kwargs}")


def test_format_suggestions_shows_correction():
    from explain_demo import build_index, format_suggestions
    index = build_index(["baarish me chhata lena"], "plain", 4, 1.0)
    text = format_suggestions(index.suggest_query("barish chata"))
    assert 'did you mean for "barish": baarish' in text
    assert 'corrected query: "baarish chhata"' in text


def test_explain_demo_suggest_flag_parses():
    from explain_demo import build_parser
    args = build_parser().parse_args(["--query", "barish", "--suggest"])
    assert args.suggest is True


def test_complete_prefix_ranks_by_frequency():
    index = BM25Index(["gaana hai", "gaana suna", "ganaa hai"], "variant", 4)
    completions = index.complete_prefix("ga")
    assert [c["term"] for c in completions] == ["gaana", "ganaa"]
    assert completions[0]["document_frequency"] == 2
    assert index.complete_prefix("zzz") == []


def test_stats_reports_document_vocab():
    index = BM25Index(["gaana accha hai", "gaana suna"], "variant", 4)
    assert index.stats()["document_vocab"] == 4


def test_explain_demo_complete_flag_parses():
    from explain_demo import build_parser
    args = build_parser().parse_args(["--complete", "ga"])
    assert args.complete == "ga"


def test_phonetic_key_collides_respellings():
    from hinglish_search import phonetic_key
    assert phonetic_key("gaana") == phonetic_key("gana")
    assert phonetic_key("baarish") == phonetic_key("barish")
    assert phonetic_key("chhata") == phonetic_key("chata")
    index = BM25Index(["gaana hai", "ghar hai"], "plain")
    top = index.suggest_terms("gana", limit=1)[0]
    assert top["term"] == "gaana" and top["same_phonetic_key"]


def test_segment_joined_token():
    index = BM25Index(["nahi aya wo", "gaana accha hai"], "plain")
    assert index.segment_token("nahiaya") == ["nahi", "aya"]
    assert index.segment_token("gaana") == []
    assert index.segment_token("zzzzqq") == []
    info = index.suggest_query("nahiaya")
    assert info["corrected_query"] == "nahi aya" and info["changed"]
    assert info["terms"][0]["segmentation"] == ["nahi", "aya"]


def test_related_and_popular_terms():
    index = BM25Index(["gaana accha hai", "gaana sunao", "baarish hai"],
                      "plain")
    related = index.related_terms("gaana")
    assert related and related[0]["term"] in ("accha", "sunao")
    assert all(r["term"] != "gaana" for r in related)
    assert index.related_terms("zzzz") == []
    popular = index.popular_terms(limit=2)
    assert popular[0]["term"] == "gaana"
    assert all(len(p["term"]) >= 3 for p in popular)


def test_evaluate_suggestions_report():
    from evaluate_suggestions import evaluate, respelling_cases
    index = BM25Index(["gaana accha hai", "baarish chhata lena"], "plain")
    cases = respelling_cases(index)
    assert cases and all(typed not in index.document_vocab
                         for typed, _original in cases)
    report = evaluate(index)
    assert report["cases"] == len(cases)
    assert 0.0 <= report["accuracy_at_1"] <= report["accuracy_at_3"] <= 1.0
