"""Real-data search evaluation on COMI-LINGUA TN (CC-BY-4.0).

Honest labelling: documents are REAL Roman-Hinglish sentences;
queries are CONSTRUCTED from the human normalization of the gold
document (changed tokens only), not real user queries. This isolates
spelling-variant matching; it is not a field search benchmark.

Protocol: learned variants/normalization mined from train only
(data_comi.py). Dev (from TN_train) used to sanity-check; test
(TN_test) scored once with frozen settings. B = variants per term
including identity. Kill criterion: if char n-grams or fuzzy match
lattice recall at similar latency/size, report that.
"""
import json, platform, random, statistics, time
from collections import defaultdict

from baselines import CharNgramIndex, PhoneticIndex, edit_distance
from data_comi import (REVISION, aligned_changes, download, load_pairs,
                       mine_variants, split_train_dev, tokenize)
from hinglish_search import BM25Index, QueryVariantIndex

STOP = set("hai hain tha thi the mein me ko ka ki ke se par aur or toh to ye yeh wo woh "
            "nahi nhi bhi hi kar kya hai".split())


class FastFuzzyIndex(BM25Index):
    """Fuzzy ED<=2 cap8 with length-bucketed vocab scan (Python; latency
    is implementation latency, not Tantivy automaton latency)."""
    def __init__(self, docs, max_dist=2, cap=8):
        super().__init__(docs, "plain")
        self.max_dist, self.cap, self.mode = max_dist, cap, "fuzzy"
        self.by_len = defaultdict(list)
        for v in self.postings:
            self.by_len[len(v)].append(v)

    def search(self, query, k=10):
        from collections import Counter
        scores = Counter()
        for w in tokenize(query):
            cand = []
            for ln in range(len(w) - self.max_dist, len(w) + self.max_dist + 1):
                for v in self.by_len.get(ln, []):
                    d = edit_distance(w, v, self.max_dist)
                    if d <= self.max_dist:
                        cand.append((d, v))
            cand.sort()
            best = {}
            for d, v in cand[:self.cap]:
                p, idf = 1.0 / (1 + d), self._idf(v)
                for doc_id, tf in self.postings[v].items():
                    dl = len(self.doc_tokens[doc_id])
                    s = idf * (tf * 2.2) / (tf + 1.2 * (0.25 + 0.75 * dl / self.avgdl)) * p
                    best[doc_id] = max(best.get(doc_id, 0), s)
            for doc_id, s in best.items():
                scores[doc_id] += s
        return [d for d, _ in scores.most_common(k)]


def build_queries(pairs, train_df, max_queries=400, seed=42):
    """Query = up to 3 rarest normalized tokens that differ from the
    original spelling (len>=3, not stopwords). Gold = that document."""
    rng = random.Random(seed)
    order = list(range(len(pairs)))
    rng.shuffle(order)
    queries = []
    for i in order:
        orig, norm = pairs[i]
        changed = [(x, y) for x, y in aligned_changes(orig, norm)
                   if len(y) >= 3 and y.isalpha() and y not in STOP and x not in STOP]
        # dedupe by normalized token, keep rarest first (train df)
        seen, terms = set(), []
        for x, y in sorted(changed, key=lambda p: train_df.get(p[1], 0)):
            if y not in seen:
                seen.add(y); terms.append(y)
        if len(terms) >= 2:
            queries.append((i, " ".join(terms[:3])))
        if len(queries) >= max_queries:
            break
    return queries


def evaluate(idx, queries, gold_offset=0):
    per, lat = [], []
    for gold, q in queries:
        gold += gold_offset
        t0 = time.perf_counter()
        res = idx.search(q, 10)
        lat.append((time.perf_counter() - t0) * 1000)
        per.append((1.0 if gold in res[:5] else 0,
                    1.0 if gold in res[:10] else 0,
                    1 / (res.index(gold) + 1) if gold in res else 0))
    n = len(per)
    rng = random.Random(7)
    boots = sorted(sum(per[rng.randrange(n)][0] for _ in range(n)) / n for _ in range(1000))
    return {"recall@5": round(sum(x[0] for x in per) / n, 4),
            "recall@5_ci95": [round(boots[25], 4), round(boots[974], 4)],
            "recall@10": round(sum(x[1] for x in per) / n, 4),
            "mrr": round(sum(x[2] for x in per) / n, 4),
            "latency_p50_ms": round(statistics.median(lat), 3),
            "latency_p95_ms": round(sorted(lat)[int(.95 * n) - 1], 3),
            "index_postings": idx.index_terms, "vocab": idx.vocab}, per


def run(split_name, eval_pairs, distractor_docs, learned, learned_map, train_df):
    # docs: eval originals first (gold indices), then train distractors
    # excluding exact duplicates of eval docs
    eval_docs = [o for o, _ in eval_pairs]
    eval_set = set(eval_docs)
    docs = eval_docs + [d for d in distractor_docs if d not in eval_set]
    queries = build_queries(eval_pairs, train_df)
    print(f"{split_name}: {len(docs)} docs, {len(queries)} queries")
    systems = {
        "plain_bm25": BM25Index(docs, "plain"),
        "learned_normalization": BM25Index(docs, "normalize", learned_map=learned_map),
        "phonetic": PhoneticIndex(docs),
        "fuzzy_ed2_cap8": FastFuzzyIndex(docs),
        "char_ngram3": CharNgramIndex(docs, 3),
    }
    for B in [2, 4]:
        systems[f"index_lattice_B{B}"] = BM25Index(docs, "variant", budget=B, learned=learned)
        systems[f"query_lattice_B{B}"] = QueryVariantIndex(docs, budget=B, learned=learned)
    systems["index_lattice_B4_rules_only"] = BM25Index(docs, "variant", budget=4, source="rules")
    systems["index_lattice_B4_learned_only"] = BM25Index(docs, "variant", budget=4,
                                                         learned=learned, source="learned")
    results, pers = {}, {}
    for name, idx in systems.items():
        results[name], pers[name] = evaluate(idx, queries)
        print(split_name, name, results[name])
    base = results["plain_bm25"]["index_postings"]
    for m in results.values():
        m["blowup"] = round(m["index_postings"] / base, 3)
    return results, queries, docs, pers


def main():
    download()
    train_all = load_pairs("data/TN_train.csv")
    test = load_pairs("data/TN_test.csv")
    train, dev = split_train_dev(train_all)
    learned, learned_map = mine_variants(train)
    train_df = defaultdict(int)
    for orig, _ in train:
        for t in set(tokenize(orig)):
            train_df[t] += 1
    train_docs = [o for o, _ in train]

    dev_results, _, _, _ = run("dev", dev, train_docs[:5000], learned, learned_map, train_df)
    test_results, queries, docs, pers = run("test", test, train_docs, learned, learned_map, train_df)

    # failure examples: lattice B4 misses at 5, fuzzy hits (and reverse)
    failures = []
    for (gold, q), lat_hit, fuz_hit in zip(queries, pers["index_lattice_B4"], pers["fuzzy_ed2_cap8"]):
        if lat_hit[0] == 0 and fuz_hit[0] == 1 and len(failures) < 5:
            failures.append({"query": q, "gold_doc": docs[gold][:160],
                             "note": "lattice B4 miss@5, fuzzy hit@5"})
    meta = {"dataset": "LingoIITGN/COMI-LINGUA TN split, CC-BY-4.0",
            "revision": REVISION,
            "documents": "real Roman-Hinglish sentences (originals)",
            "queries": "CONSTRUCTED from human normalization changed tokens; not real user queries",
            "split": f"train {len(train)} dev {len(dev)} test {len(test)} (seed 42 dev split)",
            "learned_from": "train only", "hardware": platform.machine() + " " + platform.python_version(),
            "B_definition": "variants per term incl identity",
            "fuzzy_latency_note": "Python length-bucketed scan, not Tantivy automaton"}
    json.dump({"meta": meta, "dev": dev_results, "test": test_results, "failures": failures},
              open("results/results_real.json", "w"), indent=2, ensure_ascii=False)
    print("saved results/results_real.json")


if __name__ == "__main__":
    main()
