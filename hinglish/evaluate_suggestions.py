"""Measure did-you-mean quality on respellings of real document words.

For each document word, take a lattice variant that does NOT occur in
the documents, pretend the user typed that, and check whether
suggest_terms puts the original word first (accuracy@1) or in the top
three (accuracy@3). Honest labelling: the respellings come from the
same rule families the suggester uses, so this is a sanity check on
the suggestion layer, not paper proof and not real user typos.

    python3 evaluate_suggestions.py
    python3 evaluate_suggestions.py --doc "gaana accha hai" --json
"""
import argparse
import json
import time

from explain_demo import SAMPLE_DOCS
from hinglish_search import BM25Index, load_learned, variant_lattice


def respelling_cases(index, learned=None, source="both", min_length=4):
    """(typed, original) pairs: typed is a non-document lattice variant."""
    cases = []
    for word in sorted(index.document_vocab):
        if len(word) < min_length:
            continue
        for variant, _probability in variant_lattice(
                word, budget=8, learned=learned, source=source):
            if variant != word and variant not in index.document_vocab:
                cases.append((variant, word))
                break
    return cases


def evaluate(index, learned=None, source="both"):
    cases = respelling_cases(index, learned, source)
    hits1 = hits3 = 0
    failures = []
    start = time.perf_counter()
    for typed, original in cases:
        suggestions = [s["term"] for s in index.suggest_terms(typed, limit=3)]
        if suggestions and suggestions[0] == original:
            hits1 += 1
        if original in suggestions:
            hits3 += 1
        elif len(failures) < 10:
            failures.append({"typed": typed, "expected": original,
                             "suggested": suggestions})
    elapsed_ms = (time.perf_counter() - start) * 1000
    total = len(cases)
    return {
        "cases": total,
        "accuracy_at_1": hits1 / total if total else 0.0,
        "accuracy_at_3": hits3 / total if total else 0.0,
        "mean_ms_per_suggestion": elapsed_ms / total if total else 0.0,
        "failures": failures,
        "note": "respellings from the same rule families; sanity check, "
                "not real user typos",
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--doc", action="append", dest="docs",
                        help="document text; repeat (default: samples)")
    parser.add_argument("--learned", metavar="PATH")
    parser.add_argument("--json", action="store_true")
    args = parser.parse_args()

    learned = learned_map = None
    if args.learned:
        learned, learned_map = load_learned(args.learned)
    index = BM25Index(args.docs or SAMPLE_DOCS, mode="plain",
                      learned=learned, learned_map=learned_map)
    report = evaluate(index, learned)
    if args.json:
        print(json.dumps(report, indent=2))
    else:
        print(f'cases: {report["cases"]}')
        print(f'accuracy@1: {report["accuracy_at_1"]:.3f}')
        print(f'accuracy@3: {report["accuracy_at_3"]:.3f}')
        print(f'mean ms/suggestion: {report["mean_ms_per_suggestion"]:.3f}')
        for failure in report["failures"]:
            print(f'  miss: typed "{failure["typed"]}" expected '
                  f'"{failure["expected"]}" got {failure["suggested"]}')
        print(report["note"])


if __name__ == "__main__":
    main()
