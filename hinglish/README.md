# Hinglish Variant-Lattice Search (prototype)

Budget-constrained variant-lattice tokenizer/ranking for Roman Hinglish,
designed to sit on top of [Tantivy](https://github.com/quickwit-oss/tantivy)
(MIT licence, credit to quickwit-oss; fork: SiddhantKoli/tantivy).
Only variant generation, ranking and evaluation here are original work.
**Not** claimed: first Hinglish search / first normalization.

Notation: V(w)={(v,p)} variants of w, budget B per term **including identity**
(query expansion <= B x terms; index postings grow ~B x).
Score(q,d)=sum_w max_{v in V(w)} BM25(v,d) * p(v|w)^gamma.

## Honest results (SYNTHETIC data — not paper proof)
200 templated docs / respelled queries, seed 42. hinglishNorm is a
normalization corpus (CC BY-NC-SA 4.0 per its paper), not a search
benchmark, and no direct download was found, so it was **not** used.
Respelling families overlap rule families, so numbers are optimistic.

| system | Recall@5 | 95% CI | MRR | p95 ms | blow-up |
|---|---|---|---|---|---|
| plain BM25 | 0.145 | .10-.195 | 0.094 | 0.081 | 1.0 |
| index normalization | 0.585 | .52-.65 | 0.352 | 0.240 | 1.0 |
| phonetic | 0.595 | .525-.66 | 0.359 | 0.092 | 1.0 |
| fuzzy ED2 cap8 | **0.890** | .845-.935 | 0.511 | 1.040 | 1.0 |
| char 3-grams | 0.825 | .77-.875 | 0.473 | 0.234 | 4.50 |
| index lattice B2 | 0.845 | .795-.89 | 0.507 | 0.087 | 2.0 |
| query lattice B2 | 0.785 | .73-.84 | 0.465 | 0.077 | 1.0 |
| index lattice B4/B8 | 0.845 | .795-.89 | 0.507 | 0.113/0.121 | 3.88/4.64 |

## Kill criterion — triggered in part
Fuzzy expansion **beats** the lattice on recall here (0.890 vs 0.845) at
~12x p95 latency, but synthetic vocab is only 41 terms, so fuzzy scanning
is unrealistically cheap. Char n-grams nearly match lattice recall at
similar blow-up. Conclusion: on this synthetic set the lattice's edge is
latency-at-recall, not recall itself. Real corpus + large vocab needed
before any paper claim. B>2 adds blow-up with zero recall gain here.

Failure mode: short forms collide (nhi ~ thi/bhai); weighting matters.

## Claim ledger
| claim | command | result file |
|---|---|---|
| all metrics above | `python3 evaluate.py` | results/results.json |
| graphs | `python3 evaluate.py` | results/graphs.png |
| unit tests | `python3 -m pytest tests` (or run functions) | tests/test_hinglish.py |

## Real-data results (COMI-LINGUA, CC-BY-4.0)
Words now come from a public database: [LingoIITGN/COMI-LINGUA](https://huggingface.co/datasets/LingoIITGN/COMI-LINGUA)
TN split, licence CC-BY-4.0, pinned revision `0214cb35`. Attribution:
COMI-LINGUA authors (IIT Gandhinagar Lingo group); raw CSVs are
downloaded by `data_comi.py`, not redistributed here. Learned variant
dictionary (4,282 words) + normalization map (2,987) mined from TRAIN
ONLY -> `results/learned_variants.json`.

Honest labelling: documents are REAL Roman-Hinglish sentences
(27,093 test+train-distractor docs); queries are CONSTRUCTED from the
human normalization (up to 3 rarest changed tokens, 400 queries), not
real user queries. Split: train 22,093 / dev 2,454 / test 5,000.

| system | Recall@5 | 95% CI | MRR | p95 ms | blow-up |
|---|---|---|---|---|---|
| plain_bm25 | 0.0325 | 0.0175-0.05 | 0.0228 | 2.029 | 1.0 |
| learned_normalization | 0.1825 | 0.1475-0.2225 | 0.1339 | 8.181 | 0.968 |
| phonetic | 0.2425 | 0.2025-0.285 | 0.1732 | 1.944 | 0.993 |
| fuzzy_ed2_cap8 | 0.105 | 0.0775-0.1375 | 0.0775 | 965.652 | 1.0 |
| char_ngram3 | 0.2125 | 0.175-0.2525 | 0.1455 | 28.306 | 3.808 |
| index_lattice_B2 | 0.365 | 0.3175-0.4075 | 0.272 | 5.772 | 1.972 |
| query_lattice_B2 | 0.255 | 0.2125-0.2975 | 0.1798 | 2.685 | 1.0 |
| index_lattice_B4 | 0.43 | 0.385-0.4775 | 0.3168 | 10.06 | 3.811 |
| query_lattice_B4 | 0.365 | 0.3175-0.4125 | 0.2681 | 3.803 | 1.0 |
| index_lattice_B4_rules_only | 0.165 | 0.1325-0.2 | 0.1159 | 5.336 | 3.456 |
| index_lattice_B4_learned_only | 0.3025 | 0.26-0.35 | 0.2117 | 10.802 | 2.873 |

Kill criterion NOT triggered on real data: char n-grams (0.2125,
3.81x blow-up) and fuzzy (0.105, Python scan latency, not Tantivy
automaton) do not match index lattice B4 (0.43, 3.81x) or query
lattice B4 (0.365 at 1.0x blow-up). Ablation: rules-only 0.165,
learned-only 0.3025, both 0.43 — corpus words matter most.
Failures (lattice miss, fuzzy hit) in results/results_real.json,
e.g. query "yoga rukna isha" vs doc "esha yog kandra ... rukhna".

Claim ledger (real): `python3 evaluate_real.py` ->
results/results_real.json + results/graphs_real.png;
`python3 data_comi.py` -> results/learned_variants.json.

## Next
Rust tokenizer parity with learned dictionary, real user queries,
matched-cost tuning of gamma/B on dev, Tantivy fuzzy automaton latency.

## Strong-dataset results v2 (2026-12-23)

COMI-LINGUA TN 3 annotators + MLI/MT sentences + Aksharantar Hindi
train lexicon + FineWeb-2 hin_Latn distractors. See DATASET_AUDIT.md,
DATASET_CARD.md. 59,405 docs, 1,000 constructed queries (labelled,
not real user queries), dictionaries train-only, gamma=0.5 tuned on dev.

| system | Recall@5 | 95% CI | MRR | p95 ms | blow-up |
|---|---|---|---|---|---|
| plain_bm25 | 0.028 | 0.018-0.039 | 0.024 | 3.454 | 1.0 |
| learned_normalization | 0.086 | 0.07-0.104 | 0.063 | 27.966 | 0.963 |
| phonetic | 0.21 | 0.185-0.238 | 0.1583 | 4.057 | 0.996 |
| char_ngram3 | 0.162 | 0.139-0.186 | 0.1228 | 80.897 | 4.216 |
| fuzzy_ed2_cap8 | 0.085 | 0.068-0.102 | 0.0631 | 35.185 | 1.0 |
| index_lattice_B2_merged | 0.368 | 0.34-0.399 | 0.2724 | 11.78 | 1.972 |
| index_lattice_B4_merged | 0.434 | 0.403-0.466 | 0.3251 | 22.028 | 3.869 |
| index_lattice_B8_merged | 0.449 | 0.42-0.48 | 0.3315 | 66.471 | 6.723 |
| query_lattice_B4_merged | 0.364 | 0.334-0.394 | 0.2916 | 10.348 | 1.0 |
| index_lattice_B4_comi_only | 0.346 | 0.316-0.377 | 0.2432 | 27.626 | 3.015 |
| index_lattice_B4_aksharantar_only | 0.037 | 0.025-0.05 | 0.0292 | 4.501 | 1.202 |
| index_lattice_B4_rules_only | 0.136 | 0.114-0.159 | 0.0962 | 9.868 | 3.503 |

Scale (+19,829 FineWeb docs, 79,234 total): plain 0.029, char 0.164, index lattice B4 0.471, query lattice B4 0.373.

Kill criterion NOT triggered: best baseline phonetic 0.21 / char 0.162
vs index lattice B4 0.434, query lattice B4 0.364 at 1.0x blow-up.
Ablation: COMI-only 0.346, Aksharantar-only 0.037, rules-only 0.136,
merged+rules 0.434 — corpus words matter most, external lexicon alone
is weak, combination wins. B8 0.449 at 6.7x blow-up: diminishing returns.

Claim ledger (strong): `python3 build_strong_dataset.py` ->
results/learned_strong.json + dataset_stats.json;
`python3 evaluate_strong.py` -> results/results_strong.json;
`python3 graphs_strong.py` -> results/graphs_strong.png;
`python3 check_rust_parity.py` -> results/rust_parity.txt;
`python3 manifest.py` -> results/manifest.json.

## Explainable search (2026-12-25)

`BM25Index.search_explain(query, k)` returns the same ranking as
`search`, plus why each document matched: for every query term, the
exact spelling variant that hit, its probability p(v|w), IDF, weighted
TF and BM25 contribution. Total score is the sum of match scores;
query terms that missed are absent, so partial matches and short-token
collisions are visible instead of hidden inside one number. Equal
scores now tie-break by doc_id, keeping evaluation order deterministic.

Try it:

    python3 explain_demo.py --query "gana acha hai"
    python3 explain_demo.py --query "barish chata" --mode plain   # misses
    python3 explain_demo.py --query "nahi aya" --json

Modes: `variant` (index lattice), `query` (query-time lattice, 1.0x
blow-up), `plain`, `normalize`. `--doc` repeats to search your own
sentences; `--budget` and `--gamma` expose B and the probability
exponent. Note the trace names the indexed variant: with the index
lattice a document token `nhi` is stored under `nahi` at weighted
tf 0.95, so the match reads `nahi -> nahi, tf=0.95`.

More of the same toolbox (also 2026-12-25):

- `search_explain` also returns `rank`, `coverage` (fraction of query
  terms matched), `unmatched_terms` and `highlighted_document` with
  matched tokens wrapped in `**...**` — including the indexed-form
  case, where doc token `nhi` highlights for query `nahi`.
- `search(query, k, min_coverage=1.0)` keeps only documents matching
  every query term; any threshold in [0, 1] works.
- `index.stats()` reports documents, vocab, postings, base postings
  and posting blow-up (1.0 for plain and query-lattice by construction).
- `index.lattice_for_query(query)` shows the exact variants and
  probabilities the budget bought per term.
- `load_learned(path)` reads `results/learned_variants.json` (or the
  strong-dataset file) into `(learned, learned_map)` for the index.
- Demo flags: `--learned PATH`, `--min-coverage`, `--show-lattice`,
  `--stats`, `--csv` (one row per result), `--json`.

    python3 explain_demo.py --query "nahi aaya" \
        --learned results/learned_variants.json --show-lattice --stats
    python3 explain_demo.py --query "gana acha" --csv

## Did-you-mean suggestions (2026-12-26)

When a query word does not occur in the documents at all, the index can
now suggest real document spellings instead of just missing:
`index.suggest_terms("gana")` ranks candidates that actually occur in
the documents by lattice probability plus edit distance, so a known
Hinglish respelling (`gana -> gaana`, p=0.90) beats a merely close
word. `index.suggest_query("barish chata")` leaves words that already
occur alone, replaces missing ones with their top suggestion, and
keeps a word as typed when nothing is close — it never invents a
different search silently. `index.search_with_suggestions(query)`
returns the original explained results plus corrected results only
when the original search was empty or partial; a fully matching query
is never second-guessed.

    python3 explain_demo.py --query "barish chata" --mode plain --suggest

Plain mode misses both words, suggests `baarish` / `chhata`, and shows
the corrected search finding the document. Suggestions are a
debugging and UX layer only — they do not change ranking, the
evaluation protocol, or any paper numbers.
Autocomplete uses the same real-word rule: `index.complete_prefix("ba")`
returns document words starting with the prefix, most frequent first,
and `python3 explain_demo.py --complete ba` prints them. `index.stats()`
also reports `document_vocab`, the distinct words actually in the
documents, next to the expanded index vocab.

Suggestion layer, second half (2026-12-26):

- Suggestions also use a coarse Hinglish phonetic key
  (`phonetic_key`: gaana/gana, baarish/barish collide), exposed as
  `same_phonetic_key` on each suggestion.
- `segment_token("nahiaya")` splits joined query tokens into real
  document words by dynamic programming; `suggest_query` uses it, so
  the corrected query becomes `nahi aya`. Joined words were a named
  failure pattern in FAILURES.md.
- `related_terms(word)` ranks co-occurring document words;
  `popular_terms()` lists frequent document words for empty queries.
- Demo flags: `--related TERM`, `--popular`.
- `python3 evaluate_suggestions.py` measures suggestion accuracy@1/@3
  on lattice respellings of document words. Sanity check only: the
  respellings come from the same rule families, not real user typos.

## Living index (2026-12-27)

`live_index.LiveIndex` wraps the evaluated index for real use:
documents can be added, removed and updated while their ids stay
stable (a removed id is never reused), the whole index saves to and
loads from plain JSON, and every search is logged so zero-result
queries — the ones worth fixing next — are visible in
`query_stats()` instead of silently lost.

    python3 explain_demo.py --live --query "gana acha" \
        --add-doc "kal school jana hai" --remove-id 1 \
        --query-stats --save live.json
    python3 explain_demo.py --live --load live.json --query "school jana"

Honest limit: each mutation rebuilds the underlying BM25 index, so
ranking is exactly the evaluated code path but a change costs
O(corpus). Fine for demos and small corpora; ranking and paper
numbers are unchanged.

## Phrase search (2026-12-28)

Bag-of-words search cannot tell "school jana hai" from "jana school
hai" — both contain the same words. Phrase search keeps the order:
`index.search_phrase("gana acha")` finds "gaana accha hai" (spelling
variants allowed, each match carrying its lattice probability) but not
"accha gaana hai". `max_gap` allows that many extra words between
neighbouring phrase words, and every result shows the exact span that
matched, highlighted in place. Search-box queries mix both:
`index.search_query('"school jana" kal')` requires the quoted phrase
in order and lets the free term `kal` lift documents that mention it,
without requiring it. An unmatched quote is an error, never a silent
guess. The living index exposes both with stable ids, and phrase
searches are logged, so a phrase that finds nothing shows up in the
zero-result list.

    python3 explain_demo.py --phrase "gana acha"
    python3 explain_demo.py --query '"school jana" kal' --json
    python3 explain_demo.py --live --phrase "school jana" \
        --add-doc "kal school jana hai" --query-stats

Phrase search is an opt-in layer on top of the evaluated ranking:
plain `search` / `search_explain` results and the paper numbers are
unchanged. (The first version scanned every document's tokens;
the positional index below replaced that.)

## Positional index (2026-12-29)

Phrase search no longer scans every document. The index now stores
exact word positions (`token -> {doc_id: [positions]}`, one entry
per document token, so no variant blow-up), resolves spelling
variants once per distinct document word instead of once per
occurrence, intersects the candidate documents, and runs the
word-order check only there. Results are identical to the old
scan — `tests/test_positional.py` proves that against a brute-force
oracle in plain, variant, normalize and query-time modes — and
`index.phrase_scan_stats()` reports what a phrase query actually
touched: documents checked out of documents total, candidate word
positions, and word-variant checks. The demo prints that line after
phrase and quoted-query results, including with `--live`.

    python3 explain_demo.py --phrase "gana acha"
    python3 explain_demo.py --live --phrase "school jana" \
        --add-doc "kal school jana hai"

Honest limits: variant matching still costs one check per distinct
document word per phrase term, so a huge vocabulary is the next
bottleneck, and common words still produce many candidates. Plain
ranking and the paper numbers are unchanged; this only changes how
phrase candidates are found.

Search-box operators and corpus tools (also 2026-12-29):

- `search_query` understands `+term` (must match), `-term` (must
  not match) and `term*` (prefix wildcard expanded to document
  words). Spelling variants count both ways: `-acha` excludes a
  document containing `accha`.
- `make_snippet(doc_id, positions, window)` excerpts around a match
  with the matched words highlighted; `facets(results)` counts
  frequent words across a result set for filtering.
- Living index: `remove_documents(ids)` batch-removes atomically,
  `find_duplicates()` reports exact/near-duplicate pairs by token
  overlap, `export_query_log_csv()` dumps the query log including
  zero-result rows, and snippets/facets work with stable ids.
- Demo: operators work in `--query`, plus `--facets` and
  `--live --duplicates`.

    python3 explain_demo.py --query "gana +accha -phone" --facets
    python3 explain_demo.py --live --query "scho*" --duplicates

More search and corpus tools (also 2026-12-29):

- `search_near(a, b, distance)` proximity search, either order,
  variants allowed, positional candidates only.
- `search_window(terms, window)` all terms inside one span, any order.
- Operators: `~term` fuzzy, `a|b` either-or, `term^2` boost, plus
  pagination (`offset=`) and document-length filters
  (`min_words=` / `max_words=`) on `search_query`.
- `term_stats(term)`, `expand_query(query)`, `cooccurrence()`.
- Living index: document metadata with filtering and persistence,
  JSONL import/export, `diff(other)`, query-history suggestions,
  zero-result rescue, `vacuum()`, live near/window search.
- `benchmark.py` is a labelled synthetic timing check, not a
  real-corpus latency claim.

    python3 explain_demo.py --near gana acha --distance 3
    python3 explain_demo.py --query "gana acha" --window 3
    python3 explain_demo.py --query "~scool" --facets
    python3 benchmark.py

## Snapshots, undo, transactions (2026-12-30)

The living index can now recover from its own changes, the way a
real search box has to. `snapshot("before-cleanup")` saves a named
restore point and `restore_snapshot(name)` rolls documents, metadata
and the next-id counter back to it (restoring is itself undoable).
Every document change is one `undo()` / `redo()` step — a batch add,
a JSONL import, or a whole `transaction()` block counts once, and a
transaction that hits any error rolls every change in it back, so
`apply_operations([...])` add/update/remove/set-metadata batches are
all-or-nothing. `change_log()` lists what happened in order,
`verify_integrity()` reports orphan metadata or an id counter that
would reuse a live id, and `repair()` fixes exactly those two things
without inventing or deleting documents. `clone()` copies the index
independently, snapshots export/import as plain JSON, and saved files
now carry a SHA-256 checksum: a hand-edited or corrupt save is
rejected on load instead of silently trusted (older saves without a
checksum still load; undo points are session-only and never saved).

    python3 explain_demo.py --live --snapshot before \
        --add-doc "kal school jana hai" --restore before \
        --query "gana acha" --verify --changes

Two bugs found while building this, both fixed with regression
tests: a wildcard or fuzzy term that expands to nothing (`zzzz*`)
returned every document with score 0 instead of no results, and
plain `--live` demo queries crashed because `LiveIndex.search_explain`
did not accept the demo's `offset=` (pagination and length filters
now pass through `search_query` too). Ranking and paper numbers are
unchanged; this is recovery and safety around the evaluated index.

Search tools (2026-12-31):

- Configurable `stopwords=` and `synonyms=` (synonyms match at 0.8
  weight, so the typed word still wins).
- Field terms in queries, e.g. `gana tag:music`, filtered against
  living-index metadata.
- `explain_query()` shows how a query is parsed; `compare_modes()`
  runs plain/variant/normalize side by side.
- Living index: saved searches, result grouping by metadata field,
  results CSV export, `health_report()`, gzip `backup()` /
  `load_backup()`.
- `evaluate_queries.py` is a tiny hand-labelled recall@k/MRR sanity
  harness, not paper evidence.

    python3 explain_demo.py --query gana --explain-query --compare-modes
    python3 explain_demo.py --live --query gana --health
    python3 evaluate_queries.py

Benchmark mode (1 January 2027):

    python3 benchmark.py --budgets --docs 2000 --save sweep.csv
    python3 benchmark.py --modes

Budget sweep measures index size and search time at B=1, 2, 4, 8
side by side; mode sweep compares plain/variant/normalize. Every
row is labelled synthetic: trade-off shape only, never paper
latency, and ranking/paper numbers are untouched.
