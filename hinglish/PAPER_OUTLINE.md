# Paper outline — Ambiguity-Preserving Hinglish Search

Title direction: Budget-Constrained Variant-Lattice Indexing for
Roman Hinglish Search on Tantivy.

## Claim (honest)
Keeping spelling ambiguity alive under a per-term variant budget B
improves Hinglish retrieval recall vs plain BM25, single
normalization, phonetic, fuzzy and char n-gram baselines at matched
index cost, on constructed queries over real documents.
NOT claimed: first Hinglish search, first normalization, real
user-query performance.

## Notation
- V(w) = {(v,p)} variant lattice, |V(w)| <= B incl. identity
- Score(q,d) = sum_w max_{v in V(w)} BM25(v,d) * p(v|w)^gamma
- Blowup = postings_variant / postings_plain
- B definition: variants per term; query expansion <= B x terms

## Sections
1. Introduction: Roman Hinglish spelling variation (nhi/nahi/nahin)
2. Related work: normalization (hinglishNorm, COMI-LINGUA TN),
   transliteration (Aksharantar), fuzzy/char-ngram retrieval, Tantivy
3. Method: rule variants + learned dictionary (COMI 3 annotators +
   Aksharantar lexicon), budget, gamma, index vs query lattice
4. Benchmark: DATASET_CARD.md construction, split, leakage controls
5. Results: main table, B sweep, gamma (dev), source ablation,
   FineWeb scale, latency/blow-up, failures
6. Rust implementation: token filter + embedded dictionary, parity
7. Limitations: constructed queries, alignment mining, mined noise,
   Python latency != Tantivy automaton, no user study
8. Conclusion

## Claim ledger rule
Every number in the paper links to command + commit + result file
(results/results_strong.json, dataset_stats.json, manifest.json).
Kill criterion: if char n-grams/fuzzy match lattice recall at
similar latency/size, report that as the finding.
