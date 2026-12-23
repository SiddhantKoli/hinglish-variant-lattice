# Dataset card — Hinglish variant-lattice strong benchmark

## What this is
A constructed-query retrieval benchmark over real Roman Hinglish
documents, for evaluating spelling-variant handling in search.
It is NOT a real user-query log and must be labelled as constructed.

## Sources (licence-checked, pinned)
- COMI-LINGUA, LingoIITGN (IIT Gandhinagar), CC-BY-4.0,
  rev 0214cb358e59e36da60e01d3d59ddd24df897749.
  TN train 24,547 rows x3 human annotators; TN test 5,000;
  MLI Roman sentences 7,650; MT Roman-Hindi sentences 24,662.
- Aksharantar Hindi, AI4Bharat, CC-BY (manual) / CC0 (mined),
  rev e418c1fc928d9f5393af33268472cf20c1891be8.
  Train split only: 1,298,838 transliteration pairs,
  85,249 multi-spelling native-word groups.
- FineWeb-2 hin_Latn, HuggingFaceFW, ODC-BY,
  rev af9c13333eb981300149d5ca60a8e9d659b276b9.
  97,024 Roman-Hindi web docs; 19,829 sampled as distractors only.
  Raw web quality (spam/adult pages present) — never queries/mining.

## Construction
- Split first: TN train -> train 22,093 / dev 2,454 (seed 42);
  TN test 5,000 frozen.
- Dictionaries mined from train splits only (COMI all annotators +
  Aksharantar train), merged, pruned to train-attested vocabulary:
  18,616 words (205,852 before pruning).
- Queries: up to 3 rarest annotator-1 normalized tokens that differ
  from the original spelling; 1,000 test queries. Gold = source doc.
- Docs: test originals + train + MLI + MT (~59k); scale run adds
  FineWeb distractors (~79k).

## Limitations
- Constructed queries isolate spelling matching; field performance
  needs real query logs.
- Token-alignment mining only counts equal-length sentence pairs.
- Aksharantar mined pairs contain noise; p>=0.85 filter for Rust.
- FineWeb distractors are web text, not chat Hinglish.

## Attribution
COMI-LINGUA authors (IIT Gandhinagar Lingo group); Aksharantar /
AI4Bharat; FineWeb-2 / HuggingFaceFW. Tantivy MIT, quickwit-oss.
Raw corpora are downloaded by scripts, not redistributed in this repo.
