"""Explainable Hinglish search demo.

Shows not just which documents matched, but which spelling variant of
each query term did the matching and how much score it contributed.
Useful for debugging misses from FAILURES.md by hand.

Examples:
    python3 explain_demo.py --query "gana acha hai"
    python3 explain_demo.py --query "nahi aya" --doc "wo nhi aya" --doc "thi bhai"
    python3 explain_demo.py --query "barish chata" --json
    python3 explain_demo.py --query "barish chata" --mode plain --suggest
"""
import argparse
import csv
import io
import json

from hinglish_search import BM25Index, QueryVariantIndex, load_learned
from live_index import LiveIndex

SAMPLE_DOCS = [
    "gaana accha hai, phir se sunao",
    "baarish me chhata lena mat bhoolna",
    "wo nhi aya aaj school",
    "thi bhai hai, kal pakka aayega",
    "mujhe chaiye ek accha phone",
]


def build_index(docs, mode, budget, gamma, learned=None, learned_map=None):
    if mode == "query":
        return QueryVariantIndex(docs, budget=budget, gamma=gamma,
                                 learned=learned)
    return BM25Index(docs, mode=mode, budget=budget, gamma=gamma,
                     learned=learned, learned_map=learned_map)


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


def format_phrase_results(phrase, results):
    """Readable phrase trace: the span, and each word that formed it."""
    lines = [f'phrase: "{phrase}" (word order matters, spelling may vary)']
    if not results:
        lines.append("  no documents contain that phrase in order")
    for rank, result in enumerate(results, start=1):
        span = result["span"]
        lines.append(
            f'  {rank}. doc {result["doc_id"]}  score {result["score"]:.4f}'
            f'  phrase p={result["phrase_probability"]:.2f}'
            f'  words {span["start"]}-{span["end"]}'
            f'  "{result["highlighted_document"]}"'
        )
        for match in result["matches"]:
            lines.append(
                f'       {match["query_term"]} -> '
                f'{match["document_token"]} at word {match["position"]}'
                f'  p={match["probability"]:.2f}'
            )
    return "\n".join(lines)


def format_phrase_scan(stats):
    """One line proving the positional index skipped most documents."""
    if not stats:
        return ""
    return (f'  positional index: checked {stats["documents_checked"]} '
            f'of {stats["documents_total"]} documents '
            f'({stats["candidate_positions"]} candidate word positions, '
            f'{stats["vocabulary_checked"]} word-variant checks)')


def format_suggestions(info):
    """Readable did-you-mean lines for the demo's --suggest flag."""
    lines = []
    for term in info["terms"]:
        if term.get("segmentation"):
            lines.append(f'joined words in "{term["query_term"]}": '
                         f'{" ".join(term["segmentation"])}')
            continue
        if term["in_documents"] or not term["suggestions"]:
            continue
        shown = ", ".join(
            f'{s["term"]} (distance {s["distance"]}, '
            f'p={s["lattice_probability"]:.2f})'
            for s in term["suggestions"])
        lines.append(f'did you mean for "{term["query_term"]}": {shown}')
    if info["changed"]:
        lines.append(f'corrected query: "{info["corrected_query"]}"')
    return "\n".join(lines)


def format_csv(results):
    """One row per result, for pasting into a spreadsheet or paper table."""
    buffer = io.StringIO()
    writer = csv.writer(buffer)
    writer.writerow(["rank", "doc_id", "score", "coverage", "document",
                     "matched_variants", "unmatched_terms"])
    for result in results:
        writer.writerow([
            result["rank"], result["doc_id"], f'{result["score"]:.6f}',
            f'{result["coverage"]:.3f}', result["document"],
            ";".join(f'{m["query_term"]}->{m["matched_variant"]}'
                     for m in result["matches"]),
            ";".join(result["unmatched_terms"]),
        ])
    return buffer.getvalue().rstrip("\n")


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
    parser.add_argument("--learned", metavar="PATH",
                        help="learned variant dictionary JSON, e.g. "
                             "results/learned_variants.json")
    parser.add_argument("--min-coverage", type=float, default=0.0,
                        help="only show docs matching at least this "
                             "fraction of query terms (0-1)")
    parser.add_argument("--phrase", metavar="TEXT",
                        help="phrase search: words must occur in this "
                             "order, spelling variants allowed; "
                             "overrides --query")
    parser.add_argument("--max-gap", type=int, default=0,
                        help="with --phrase or a quoted --query: extra "
                             "words allowed between phrase words")
    parser.add_argument("--suggest", action="store_true",
                        help="show did-you-mean spellings and, when the "
                             "search is weak, results for the corrected query")
    parser.add_argument("--related", metavar="TERM",
                        help="show document words that co-occur with TERM")
    parser.add_argument("--popular", action="store_true",
                        help="show most frequent document words and exit")
    parser.add_argument("--complete", metavar="PREFIX",
                        help="autocomplete a half-typed term from "
                             "document words and exit")
    parser.add_argument("--show-lattice", action="store_true",
                        help="print the variant lattice searched per term")
    parser.add_argument("--stats", action="store_true",
                        help="print index size and posting blow-up")
    parser.add_argument("--live", action="store_true",
                        help="use the living index: stable ids, add/remove, "
                             "save/load and a query log")
    parser.add_argument("--add-doc", action="append", dest="add_docs",
                        help="with --live: add a document (repeatable)")
    parser.add_argument("--remove-id", action="append", type=int,
                        dest="remove_ids",
                        help="with --live: remove a stable document id")
    parser.add_argument("--save", metavar="PATH",
                        help="with --live: save the index as JSON")
    parser.add_argument("--load", metavar="PATH",
                        help="with --live: load a saved index instead "
                             "of the sample documents")
    parser.add_argument("--near", nargs=2, metavar=("WORD", "WORD"),
                        help="proximity search: two words close together")
    parser.add_argument("--distance", type=int, default=3,
                        help="with --near: max words apart")
    parser.add_argument("--window", type=int, default=0,
                        help="window search: all query words within "
                             "this many words, any order")
    parser.add_argument("--offset", type=int, default=0,
                        help="skip this many results (pagination)")
    parser.add_argument("--max-words", type=int, default=0,
                        help="only documents with at most this many words")
    parser.add_argument("--explain-query", action="store_true",
                        help="show how the query is parsed, then search")
    parser.add_argument("--compare-modes", action="store_true",
                        help="same query under plain/variant/normalize")
    parser.add_argument("--health", action="store_true",
                        help="with --live: print the index health report")
    parser.add_argument("--expand", action="store_true",
                        help="show related terms that could widen the query")
    parser.add_argument("--cooccurrence", action="store_true",
                        help="show strongest word pairs in the documents")
    parser.add_argument("--facets", action="store_true",
                        help="show frequent words across the results")
    parser.add_argument("--duplicates", action="store_true",
                        help="with --live: show duplicate document pairs")
    parser.add_argument("--snapshot", metavar="NAME",
                        help="with --live: take a named restore point "
                             "before --add-doc/--remove-id run")
    parser.add_argument("--restore", metavar="NAME",
                        help="with --live: roll back to a snapshot "
                             "after --add-doc/--remove-id run")
    parser.add_argument("--undo", action="store_true",
                        help="with --live: undo the last document "
                             "change after --add-doc/--remove-id run")
    parser.add_argument("--verify", action="store_true",
                        help="with --live: check index integrity")
    parser.add_argument("--changes", action="store_true",
                        help="with --live: show the document change log")
    parser.add_argument("--query-stats", action="store_true",
                        help="with --live: show query log totals and "
                             "zero-result queries")
    output = parser.add_mutually_exclusive_group()
    output.add_argument("--json", action="store_true",
                        help="print raw JSON instead of the readable trace")
    output.add_argument("--csv", action="store_true",
                        help="print one CSV row per result")
    return parser


def _is_operator_query(query):
    return ('"' in query or any(
        token[:1] in "+-" or token.endswith("*")
        for token in query.split()))


def _print_facets(index, results):
    shown = ", ".join(f'{f["term"]} ({f["documents"]})'
                      for f in index.facets(results))
    print(f"facets: {shown or 'nothing'}")


def run_live(args, docs):
    """Living-index demo: mutate, search, persist, inspect the log."""
    learned = learned_map = None
    if args.learned:
        learned, learned_map = load_learned(args.learned)
    if args.load:
        index = LiveIndex.load(args.load)
        print(f"loaded {len(index)} documents from {args.load}")
    else:
        index = LiveIndex(docs, mode=args.mode, budget=args.budget,
                          gamma=args.gamma, learned=learned,
                          learned_map=learned_map)
    if args.snapshot:
        point = index.snapshot(args.snapshot)
        print(f"snapshot {point['name']!r}: {point['documents']} documents")
    for text in args.add_docs or []:
        print(f"added doc {index.add_document(text)}: {text!r}")
    for doc_id in args.remove_ids or []:
        print(f"removed doc {doc_id}: {index.remove_document(doc_id)!r}")
    if args.restore:
        restored = index.restore_snapshot(args.restore)
        print(f"restored snapshot {restored['name']!r}: "
              f"{restored['documents']} documents")
    if args.undo:
        print("undid last change" if index.undo()
              else "nothing to undo")
    if args.phrase:
        results = index.search_phrase(args.phrase, args.k, args.max_gap)
        print(format_phrase_results(args.phrase, results))
        print(format_phrase_scan(index.phrase_scan_stats()))
    elif _is_operator_query(args.query) or args.max_words:
        results = index.search_query(args.query, args.k, args.max_gap,
                                     offset=args.offset,
                                     max_words=args.max_words or None)
        print(format_results(args.query, results))
        if '"' in args.query:
            print(format_phrase_scan(index.phrase_scan_stats()))
    else:
        results = index.search_explain(args.query, args.k,
                                       args.min_coverage,
                                       offset=args.offset)
        print(format_results(args.query, results))
    if args.facets:
        _print_facets(index, results)
    if args.health:
        print(index.health_report())
    if args.duplicates:
        pairs = index.find_duplicates()
        if pairs:
            for pair in pairs:
                print(f'duplicate docs {pair["doc_ids"]}: '
                      f'{pair["similarity"]:.0%} same words')
        else:
            print("no duplicate documents")
    if args.query_stats:
        stats = index.query_stats()
        print(f'queries logged: {stats["queries"]}, '
              f'zero-result: {stats["zero_result_queries"]} '
              f'({stats["zero_result_rate"]:.0%})')
        for query in stats["zero_result_list"]:
            print(f'  no results for: "{query}"')
    if args.verify:
        report = index.verify_integrity()
        print(f"integrity: {'ok' if report['ok'] else 'PROBLEMS'} "
              f"({report['documents']} documents, "
              f"{report['snapshots']} snapshots)")
        for issue in report["issues"]:
            print(f"  issue: {issue}")
    if args.changes:
        for entry in index.change_log():
            detail = f" {entry['detail']}" if entry["detail"] else ""
            print(f"change {entry['seq']}: {entry['op']} "
                  f"docs {entry['doc_ids']}{detail}")
    if args.save:
        index.save(args.save)
        print(f"saved {len(index)} documents to {args.save}")


def main():
    parser = build_parser()
    args = parser.parse_args()

    if not 0.0 <= args.min_coverage <= 1.0:
        parser.error("--min-coverage must be between 0 and 1")
    if args.max_gap < 0:
        parser.error("--max-gap must be at least 0")
    if args.phrase and args.csv:
        parser.error("--csv does not apply to --phrase; use --json")
    docs = args.docs or SAMPLE_DOCS
    if args.live:
        run_live(args, docs)
        return
    if args.complete:
        learned = learned_map = None
        if args.learned:
            learned, learned_map = load_learned(args.learned)
        index = build_index(docs, args.mode, args.budget, args.gamma,
                            learned, learned_map)
        for completion in index.complete_prefix(args.complete):
            print(f'{completion["term"]} '
                  f'({completion["document_frequency"]}x in documents)')
        return
    learned = learned_map = None
    if args.learned:
        learned, learned_map = load_learned(args.learned)
    index = build_index(docs, args.mode, args.budget, args.gamma,
                        learned, learned_map)
    if args.popular:
        for item in index.popular_terms():
            print(f'{item["term"]} ({item["document_frequency"]}x)')
        return
    if args.near:
        results = index.search_near(args.near[0], args.near[1],
                                    args.distance, args.k)
        for r in results:
            print(f'  {r["rank"]}. doc {r["doc_id"]}  '
                  f'distance {r["distance"]}  '
                  f'"{r["highlighted_document"]}"')
        return
    if args.window:
        results = index.search_window(args.query, args.window, args.k)
        for r in results:
            print(f'  {r["rank"]}. doc {r["doc_id"]}  '
                  f'span {r["span_length"]}  '
                  f'"{r["highlighted_document"]}"')
        return
    if args.phrase:
        results = index.search_phrase(args.phrase, args.k, args.max_gap)
    elif _is_operator_query(args.query):
        results = index.search_query(args.query, args.k, args.max_gap,
                                     offset=args.offset,
                                     max_words=args.max_words or None)
    else:
        results = index.search_explain(args.query, args.k,
                                       args.min_coverage,
                                       offset=args.offset)
    suggestion_info = (index.suggest_query(args.query)
                       if args.suggest and not args.phrase else None)
    lattice = index.lattice_for_query(args.phrase or args.query)
    if args.csv:
        print(format_csv(results))
    elif args.json:
        payload = {"query": args.phrase or args.query, "results": results}
        if suggestion_info is not None:
            payload["suggestions"] = suggestion_info
        if args.show_lattice:
            payload["lattice"] = {
                term: [[v, p] for v, p in variants]
                for term, variants in lattice.items()
            }
        if args.stats:
            payload["stats"] = index.stats()
        if args.phrase or '"' in args.query:
            payload["phrase_scan"] = index.phrase_scan_stats()
        print(json.dumps(payload, indent=2))
    else:
        if args.stats:
            stats = index.stats()
            print(f'index: {stats["documents"]} docs, vocab {stats["vocab"]}, '
                  f'postings {stats["postings"]} '
                  f'(blow-up {stats["blowup"]:.2f}x)')
        if args.show_lattice:
            for term, variants in lattice.items():
                shown = ", ".join(f"{v} ({p:.2f})" for v, p in variants)
                print(f"lattice {term}: {shown}")
        if args.phrase:
            print(format_phrase_results(args.phrase, results))
            print(format_phrase_scan(index.phrase_scan_stats()))
        else:
            print(format_results(args.query, results))
            if '"' in args.query:
                print(format_phrase_scan(index.phrase_scan_stats()))
        if args.facets:
            _print_facets(index, results)
        if args.explain_query:
            print(index.explain_query(args.query)["parsed"])
        if args.compare_modes:
            for mode, ranked in index.compare_modes(args.query).items():
                print(f"{mode}: {[r['doc_id'] for r in ranked]}")
        if args.expand:
            for term, related in index.expand_query(args.query).items():
                shown = ", ".join(r["term"] for r in related)
                print(f'expand "{term}": {shown}')
        if args.cooccurrence:
            for pair in index.cooccurrence(limit=5):
                print(f'pair {" + ".join(pair["terms"])}: '
                      f'{pair["documents"]} documents')
        if args.related:
            related = index.related_terms(args.related)
            shown = ", ".join(f'{r["term"]} ({r["score"]:.2f})'
                              for r in related)
            print(f'related to "{args.related}": {shown or "nothing"}')
        if suggestion_info is not None:
            shown = format_suggestions(suggestion_info)
            if shown:
                print(shown)
            weak = not results or max(r["coverage"] for r in results) < 1.0
            if suggestion_info["changed"] and weak:
                corrected = index.search_explain(
                    suggestion_info["corrected_query"], args.k)
                print(format_results(suggestion_info["corrected_query"],
                                     corrected))


if __name__ == "__main__":
    main()
