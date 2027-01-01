import os
import sys

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
from benchmark import budget_sweep, format_table, make_docs, mode_sweep, rows_to_csv


def test_budget_sweep_shape_and_labels():
    rows = budget_sweep(make_docs(100), budgets=(1, 4), repeats=1)
    assert [r["budget"] for r in rows] == [1, 4]
    assert rows[1]["postings"] > rows[0]["postings"]
    assert all(r["synthetic"] for r in rows)
    assert "synthetic" in format_table(rows)
    assert "budget,documents" in rows_to_csv(rows)


def test_mode_sweep():
    rows = mode_sweep(make_docs(100))
    assert [r["mode"] for r in rows] == ["plain", "variant", "normalize"]
    assert rows[1]["blowup"] > rows[0]["blowup"]
