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
