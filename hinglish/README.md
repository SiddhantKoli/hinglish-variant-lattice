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
