"""Synthetic timing check: positional phrase vs plain search.

Labelled synthetic on purpose: repetitive vocabulary, generated
documents. It proves the code paths run and gives a rough local
timing, never a real-corpus latency claim.
"""
import random
import time

from hinglish_search import BM25Index

WORDS = ["gaana", "accha", "hai", "school", "jana", "kal", "khana",
         "baarish", "chhata", "nahi", "aya", "bahut", "theek", "gaya"]


def make_docs(count=2000, seed=42):
    rng = random.Random(seed)
    return [" ".join(rng.choice(WORDS) for _ in range(8))
            for _ in range(count)]


def main():
    docs = make_docs()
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
