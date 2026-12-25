"""Explainable Hinglish search demo.

Shows not just which documents matched, but which spelling variant of
each query term did the matching and how much score it contributed.
Useful for debugging misses from FAILURES.md by hand.

Examples:
    python3 explain_demo.py --query "gana acha hai"
    python3 explain_demo.py --query "nahi aya" --doc "wo nhi aya" --doc "thi bhai"
    python3 explain_demo.py --query "barish chata" --json
"""
import argparse
import json

from hinglish_search import BM25Index, QueryVariantIndex

SAMPLE_DOCS = [
    "gaana accha hai, phir se sunao",
    "baarish me chhata lena mat bhoolna",
    "wo nhi aya aaj school",
    "thi bhai hai, kal pakka aayega",
    "mujhe chaiye ek accha phone",
]


def build_index(docs, mode, budget, gamma):
    if mode == "query":
        return QueryVariantIndex(docs, budget=budget, gamma=gamma)
    return BM25Index(docs, mode=mode, budget=budget, gamma=gamma)


def format_results(query, results):
    lines = [f'query: "{query}"']
    if not results:
        lines.append("  no documents matched")
    for rank, result in enumerate(results, start=1):
        lines.append(
            f'  {rank}. doc {result["doc_id"]}  score {result["score"]:.4f}'
            f'  coverage {result.get("coverage", 1.0):.0%}'
            f'  "{result.get("highlighted_document", result["document"])}"'
        )
        if result.get("unmatched_terms"):
            lines.append(
                f'       unmatched: {", ".join(result["unmatched_terms"])}'
            )
        for match in result["matches"]:
            lines.append(
                f'       {match["query_term"]} -> {match["matched_variant"]}'
                f'  p={match["probability"]:.2f} idf={match["idf"]:.3f}'
                f' tf={match["tf"]:.2f} +{match["score"]:.4f}'
            )
    return "\n".join(lines)


def positive_int(value):
    number = int(value)
    if number < 1:
        raise argparse.ArgumentTypeError("must be at least 1")
    return number


def build_parser():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--query", default="gana acha hai")
    parser.add_argument(
        "--doc", action="append", dest="docs",
        help="document text; repeat for more (default: built-in samples)",
    )
    parser.add_argument(
        "--mode", choices=["variant", "query", "plain", "normalize"],
        default="variant",
        help="variant=index lattice, query=query-time lattice only",
    )
    parser.add_argument("--budget", type=positive_int, default=4,
                        help="variants per term including identity")
    parser.add_argument("--gamma", type=float, default=1.0,
                        help="exponent on variant probability")
    parser.add_argument("--k", type=positive_int, default=5)
    parser.add_argument("--json", action="store_true",
                        help="print raw JSON instead of the readable trace")
    return parser


def main():
    args = build_parser().parse_args()

    docs = args.docs or SAMPLE_DOCS
    index = build_index(docs, args.mode, args.budget, args.gamma)
    results = index.search_explain(args.query, args.k)
    if args.json:
        print(json.dumps({"query": args.query, "results": results}, indent=2))
    else:
        print(format_results(args.query, results))


if __name__ == "__main__":
    main()
