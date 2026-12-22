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

## Rust tokenizer (in this fork)
`HinglishVariantFilter` in `src/tokenizer/hinglish_variant_filter.rs`
implements the same lattice as a Tantivy token filter: identity first,
variants by descending confidence, at most B tokens per term, all at the
original position/offsets. Tantivy tokens carry no weight, so p(v|w) is
used for ordering/budget truncation only; weighted max-over-variants
scoring remains in the Python prototype. Run:
`cargo test --lib hinglish` and
`cargo run --example hinglish_variant_search`.

## Next
Real hinglishNorm access + train/dev/test split, rules frozen before test,
large-vocab fuzzy latency scaling.
