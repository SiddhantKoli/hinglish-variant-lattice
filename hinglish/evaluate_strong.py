"""Strong-dataset evaluation v2.

Docs: COMI TN test originals (gold) + TN train + MLI Roman + MT Roman
Hindi sentences (~59k real docs); scale run adds 20k FineWeb-2
hin_Latn web docs. Queries: CONSTRUCTED from annotator-1 human
normalization changed tokens (labelled, not real user queries),
1,000 test queries. Dictionaries train-only (build_strong_dataset.py).
Baselines: plain BM25, learned normalization, phonetic, char 3-grams,
fuzzy ED<=2 cap8 (deletion-neighbourhood candidates). Lattice B sweep,
source ablation (COMI / Aksharantar / rules / merged), gamma tuned on
dev only. Kill criterion reported either way.
"""
import json, platform, random, statistics, time
from collections import Counter, defaultdict

from baselines import CharNgramIndex, PhoneticIndex, edit_distance
from build_strong_dataset import split_train_dev
from data_strong import (aligned_changes, load_fineweb_hin_latn,
                         load_mli_sentences, load_mt_roman_hindi,
                         load_tn_all_annotators, tokenize)
from evaluate_real import STOP
from hinglish_search import BM25Index, QueryVariantIndex


class DeletionFuzzyIndex(BM25Index):
    """Fuzzy ED<=2 cap8 via deletion neighbourhood (SymSpell-style).

    Same candidate semantics as v1 length-bucket scan, far faster at
    59k-doc vocab; latency still Python, not Tantivy automaton.
    """
    def __init__(self, docs, max_dist=2, cap=8):
        super().__init__(docs, "plain")
        self.max_dist, self.cap = max_dist, cap
        self.deletes = defaultdict(set)
        for v in self.postings:
            for d in self._deletes(v, max_dist):
                self.deletes[d].add(v)

    @staticmethod
    def _deletes(w, dist):
        out, frontier = {w}, {w}
        for _ in range(dist):
            frontier = {x[:i] + x[i + 1:] for x in frontier for i in range(len(x))}
            out |= frontier
        return out

    def search(self, query, k=10):
        scores = Counter()
        for w in tokenize(query):
            cand = set()
            for d in self._deletes(w, self.max_dist):
                cand |= self.deletes.get(d, set())
            scored = sorted((edit_distance(w, v, self.max_dist), v) for v in cand)
            best = {}
            for dist, v in [x for x in scored if x[0] <= self.max_dist][:self.cap]:
                p, idf = 1.0 / (1 + dist), self._idf(v)
                for doc_id, tf in self.postings[v].items():
                    dl = len(self.doc_tokens[doc_id])
                    s = idf * (tf * 2.2) / (tf + 1.2 * (0.25 + 0.75 * dl / self.avgdl)) * p
                    best[doc_id] = max(best.get(doc_id, 0), s)
            for doc_id, s in best.items():
                scores[doc_id] += s
        return [d for d, _ in scores.most_common(k)]


def build_queries(rows, train_df, max_queries=1000, seed=42):
    rng = random.Random(seed)
    order = list(range(len(rows)))
    rng.shuffle(order)
    queries = []
    for i in order:
        orig, norms = rows[i]
        changed = [(x, y) for x, y in aligned_changes(orig, norms[0])
                   if len(y) >= 3 and y.isalpha() and y not in STOP and x not in STOP]
        seen, terms = set(), []
        for x, y in sorted(changed, key=lambda p: train_df.get(p[1], 0)):
            if y not in seen:
                seen.add(y)
                terms.append(y)
        if len(terms) >= 2:
            queries.append((i, " ".join(terms[:3])))
        if len(queries) >= max_queries:
            break
    return queries


def evaluate(idx, queries):
    per, lat = [], []
    for gold, q in queries:
        t0 = time.perf_counter()
        res = idx.search(q, 10)
        lat.append((time.perf_counter() - t0) * 1000)
        per.append((1.0 if gold in res[:5] else 0,
                    1.0 if gold in res[:10] else 0,
                    1 / (res.index(gold) + 1) if gold in res else 0))
    n = len(per)
    rng = random.Random(7)
    boots = sorted(sum(per[rng.randrange(n)][0] for _ in range(n)) / n
                   for _ in range(1000))
    return {"recall@5": round(sum(x[0] for x in per) / n, 4),
            "recall@5_ci95": [round(boots[25], 4), round(boots[974], 4)],
            "recall@10": round(sum(x[1] for x in per) / n, 4),
            "mrr": round(sum(x[2] for x in per) / n, 4),
            "latency_p50_ms": round(statistics.median(lat), 3),
            "latency_p95_ms": round(sorted(lat)[int(.95 * n) - 1], 3),
            "index_postings": idx.index_terms, "vocab": idx.vocab}, per


def run_systems(docs, queries, systems):
    results, pers = {}, {}
    for name, make in systems.items():
        t0 = time.time()
        idx = make(docs)
        results[name], pers[name] = evaluate(idx, queries)
        print(name, results[name], f"({time.time()-t0:.0f}s)", flush=True)
        del idx
    base = results["plain_bm25"]["index_postings"]
    for m in results.values():
        m["blowup"] = round(m["index_postings"] / base, 3)
    return results, pers


def main():
    lex = json.load(open("results/learned_strong.json"))
    merged, comi = lex["learned"], lex["comi_learned"]
    akshar, learned_map = lex["aksharantar_learned"], lex["learned_map"]
    # JSON lists -> tuples for variant_lattice
    tup = lambda d: {w: [(v, p) for v, p in vs] for w, vs in d.items()}
    merged, comi, akshar = tup(merged), tup(comi), tup(akshar)

    train_all = load_tn_all_annotators("data/TN_train.csv")
    test = load_tn_all_annotators("data/TN_test.csv")
    train, dev = split_train_dev(train_all)
    train_df = Counter()
    for orig, _ in train:
        train_df.update(set(tokenize(orig)))

    # --- dev gamma tuning (query lattice B4, dev docs + train subset) ---
    dev_docs = [o for o, _ in dev] + [o for o, _ in train[:8000]]
    dev_queries = build_queries(dev, train_df, max_queries=400)
    dev_results = {}
    for gamma in (0.5, 1.0, 2.0):
        idx = QueryVariantIndex(dev_docs, budget=4, gamma=gamma, learned=merged)
        dev_results[f"query_lattice_B4_gamma{gamma}"], _ = evaluate(idx, dev_queries)
        print("dev", gamma, dev_results[f"query_lattice_B4_gamma{gamma}"], flush=True)
    best_gamma = max((0.5, 1.0, 2.0),
                     key=lambda g: dev_results[f"query_lattice_B4_gamma{g}"]["recall@5"])
    print("best gamma on dev:", best_gamma)

    # --- main test: ~59k real docs, 1000 constructed queries ---
    test_docs = [o for o, _ in test]
    distractors = ([o for o, _ in train] + load_mli_sentences("data/MLI_train.csv")
                   + load_mt_roman_hindi("data/MT_train.csv"))
    docs = test_docs + [d for d in distractors if d not in set(test_docs)]
    queries = build_queries(test, train_df, max_queries=1000)
    print(f"main: {len(docs)} docs, {len(queries)} queries", flush=True)
    systems = {
        "plain_bm25": lambda d: BM25Index(d, "plain"),
        "learned_normalization": lambda d: BM25Index(d, "normalize", learned_map=learned_map),
        "phonetic": lambda d: PhoneticIndex(d),
        "char_ngram3": lambda d: CharNgramIndex(d, 3),
        "fuzzy_ed2_cap8": lambda d: DeletionFuzzyIndex(d),
        "index_lattice_B2_merged": lambda d: BM25Index(d, "variant", budget=2, learned=merged),
        "index_lattice_B4_merged": lambda d: BM25Index(d, "variant", budget=4, learned=merged),
        "index_lattice_B8_merged": lambda d: BM25Index(d, "variant", budget=8, learned=merged),
        "query_lattice_B4_merged": lambda d: QueryVariantIndex(d, budget=4, gamma=best_gamma, learned=merged),
        "index_lattice_B4_comi_only": lambda d: BM25Index(d, "variant", budget=4, learned=comi, source="learned"),
        "index_lattice_B4_aksharantar_only": lambda d: BM25Index(d, "variant", budget=4, learned=akshar, source="learned"),
        "index_lattice_B4_rules_only": lambda d: BM25Index(d, "variant", budget=4, source="rules"),
    }
    test_results, pers = run_systems(docs, queries, systems)

    # --- scale: +20k FineWeb Roman-Hindi web docs ---
    fineweb = load_fineweb_hin_latn(max_docs=20000)
    scale_docs = docs + [d for d in fineweb if d not in set(test_docs)]
    print(f"scale: {len(scale_docs)} docs (+{len(fineweb)} FineWeb)", flush=True)
    scale_systems = {
        "plain_bm25": systems["plain_bm25"],
        "char_ngram3": systems["char_ngram3"],
        "index_lattice_B4_merged": systems["index_lattice_B4_merged"],
        "query_lattice_B4_merged": systems["query_lattice_B4_merged"],
    }
    scale_results, _ = run_systems(scale_docs, queries, scale_systems)

    failures = []
    for (gold, q), lat_hit, fuz_hit in zip(
            queries, pers["index_lattice_B4_merged"], pers["fuzzy_ed2_cap8"]):
        if lat_hit[0] == 0 and fuz_hit[0] == 1 and len(failures) < 8:
            failures.append({"query": q, "gold_doc": docs[gold][:160],
                             "note": "lattice B4 miss@5, fuzzy hit@5"})
    meta = {"dataset": "COMI-LINGUA TN/MLI/MT (CC-BY-4.0) + Aksharantar Hindi "
                       "train lexicon (CC-BY/CC0) + FineWeb-2 hin_Latn (ODC-BY)",
            "documents": f"{len(docs)} main / {len(scale_docs)} scale, real sentences/docs",
            "queries": f"{len(queries)} CONSTRUCTED from annotator-1 normalization; "
                       "not real user queries",
            "split": "TN train 22093 / dev 2454 / test 5000 (seed 42); dictionaries train-only",
            "best_gamma_dev": best_gamma,
            "B_definition": "variants per term incl identity",
            "hardware": platform.machine() + " " + platform.python_version(),
            "fuzzy_note": "deletion-neighbourhood candidates, Python latency"}
    json.dump({"meta": meta, "dev_gamma": dev_results, "test": test_results,
               "scale_fineweb20k": scale_results, "failures": failures},
              open("results/results_strong.json", "w"), indent=2, ensure_ascii=False)
    print("saved results/results_strong.json")


if __name__ == "__main__":
    main()
