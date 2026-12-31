"""Tiny labelled-query evaluation: recall@k and MRR, honestly small.

Cases are (query, relevant doc_ids) written by hand for the demo
corpus. This is a sanity harness for ranking changes, not paper
evidence; the paper numbers come from the strong-dataset protocol.
"""
from hinglish_search import BM25Index

CASES = [
    ("gana acha", {0}),
    ("barish chata", {1}),
    ("school jana", {2}),
    ("nhi aya", {3}),
]
DOCS = ["gaana accha hai", "baarish me chhata lao",
        "school jana hai kal", "wo nahi aya aaj"]


def evaluate(index=None, cases=CASES, k=3):
    index = index or BM25Index(DOCS, "variant", 4)
    hits = reciprocal = 0.0
    for query, relevant in cases:
        ranked = [r["doc_id"] for r in index.search_explain(query, k)]
        if relevant & set(ranked):
            hits += 1
        for rank, doc_id in enumerate(ranked, start=1):
            if doc_id in relevant:
                reciprocal += 1.0 / rank
                break
    total = len(cases) or 1
    return {"cases": len(cases), "recall_at_k": hits / total,
            "mrr": reciprocal / total, "k": k}


if __name__ == "__main__":
    print(evaluate())
