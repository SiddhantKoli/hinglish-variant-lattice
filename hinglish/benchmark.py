"""Synthetic timing check: positional phrase vs plain search.

Labelled synthetic on purpose: repetitive vocabulary, generated
documents. It proves the code paths run and gives a rough local
timing, never a real-corpus latency claim.
"""
import argparse
import csv
import io
import json
import random
import statistics
import time

from hinglish_search import BM25Index

WORDS = ["gaana", "accha", "hai", "school", "jana", "kal", "khana",
         "baarish", "chhata", "nahi", "aya", "bahut", "theek", "gaya"]


def make_docs(count=2000, seed=42):
    rng = random.Random(seed)
    return [" ".join(rng.choice(WORDS) for _ in range(8))
            for _ in range(count)]


QUERIES = ["gana acha", "barish chata", "school jana", "nhi aya"]


def budget_sweep(docs, budgets=(1, 2, 4, 8), repeats=3):
    """Index size and search time per variant budget B.

    Synthetic documents, honest label in every row: this measures
    the trade-off shape, never paper latency.
    """
    rows = []
    for budget in budgets:
        start = time.perf_counter()
        index = BM25Index(docs, "variant", budget)
        build_ms = (time.perf_counter() - start) * 1000
        times = []
        for _ in range(repeats):
            for query in QUERIES:
                start = time.perf_counter()
                index.search_explain(query)
                times.append((time.perf_counter() - start) * 1000)
        stats = index.stats()
        rows.append({
            "budget": budget,
            "documents": len(docs),
            "postings": stats["postings"],
            "blowup": round(stats["blowup"], 3),
            "build_ms": round(build_ms, 2),
            "search_ms_median": round(statistics.median(times), 3),
            "search_ms_p95": round(
                sorted(times)[int(len(times) * 0.95) - 1], 3),
            "synthetic": True,
        })
    return rows


def mode_sweep(docs, modes=("plain", "variant", "normalize")):
    """Same synthetic corpus, three ranking modes, size and speed."""
    rows = []
    for mode in modes:
        start = time.perf_counter()
        index = BM25Index(docs, mode, 4)
        build_ms = (time.perf_counter() - start) * 1000
        start = time.perf_counter()
        for query in QUERIES:
            index.search_explain(query)
        search_ms = (time.perf_counter() - start) * 1000 / len(QUERIES)
        stats = index.stats()
        rows.append({"mode": mode, "postings": stats["postings"],
                     "blowup": round(stats["blowup"], 3),
                     "build_ms": round(build_ms, 2),
                     "search_ms_mean": round(search_ms, 3),
                     "synthetic": True})
    return rows


def format_table(rows):
    lines = ["budget  postings  blowup  build_ms  search_ms_median  p95",
             "------  --------  ------  --------  ----------------  ---"]
    for row in rows:
        lines.append(
            f"{row['budget']:<6}  {row['postings']:<8}  "
            f"{row['blowup']:<6}  {row['build_ms']:<8}  "
            f"{row['search_ms_median']:<16}  {row['search_ms_p95']}")
    lines.append("(synthetic documents; trade-off shape only, "
                 "not paper latency)")
    return "\n".join(lines)


def rows_to_csv(rows):
    buffer = io.StringIO()
    writer = csv.DictWriter(buffer, fieldnames=list(rows[0]))
    writer.writeheader()
    writer.writerows(rows)
    return buffer.getvalue()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--budgets", action="store_true",
                        help="sweep variant budgets B=1,2,4,8")
    parser.add_argument("--modes", action="store_true",
                        help="compare plain/variant/normalize modes")
    parser.add_argument("--docs", type=int, default=2000)
    parser.add_argument("--save", metavar="PATH",
                        help="save sweep rows as JSON or CSV by suffix")
    args = parser.parse_args()
    docs = make_docs(args.docs)
    if args.modes:
        for row in mode_sweep(docs):
            print(row)
        return
    if args.budgets:
        rows = budget_sweep(docs)
        print(format_table(rows))
        if args.save:
            text = rows_to_csv(rows) if args.save.endswith(".csv") \
                else json.dumps(rows, indent=2)
            with open(args.save, "w", encoding="utf-8") as handle:
                handle.write(text)
            print(f"saved {len(rows)} rows to {args.save}")
        return
    start = time.perf_counter()
    index = BM25Index(docs, "variant", 4)
    build = time.perf_counter() - start
    for label, run in [
            ("plain search", lambda: index.search_explain("gana acha")),
            ("phrase search", lambda: index.search_phrase("gana acha")),
            ("near search", lambda: index.search_near("gana", "acha"))]:
        start = time.perf_counter()
        results = run()
        elapsed = (time.perf_counter() - start) * 1000
        print(f"{label}: {len(results)} results in {elapsed:.1f} ms")
    print(f"build: {len(docs)} synthetic docs in {build:.2f} s")
    print("phrase scan:", index.phrase_scan_stats())


if __name__ == "__main__":
    main()
