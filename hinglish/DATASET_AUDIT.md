# Strong-dataset audit (2026-12-23)

Goal: larger, licence-clean Roman Hinglish data for the variant-lattice
paper, beyond COMI-LINGUA TN annotator-1 only. Candidates checked on
Hugging Face / Kaggle / GitHub; licence and provenance decide, not size.

| dataset | size | licence | verdict |
|---|---|---|---|
| COMI-LINGUA (LingoIITGN, IIT Gandhinagar) | TN 24,547 train / 5,000 test rows x3 annotators; MT/MLI/LID/NER/POS tasks | CC-BY-4.0 | USE: all 3 TN annotators for train variant mining; MT/MLI sentences as extra real distractors |
| Aksharantar Hindi (AI4Bharat) | hin.zip 33 MB; ~2.9M Hindi transliteration pairs (train/val/test) | CC-BY (manual) / CC0 (mined packaging) | USE: train split only, group Roman spellings by Devanagari native word = external variant lexicon |
| FineWeb-2 hin_Latn (HuggingFaceFW) | 96k Roman-Hindi web docs, 198 MB train parquet | ODC-BY | USE (sample): large real distractor corpus for scale test; test parquet 2.1 MB first |
| findnitai/english-to-hinglish | 27 MB JSON, TOP/CMU-Dog/HinGE/PHINC aggregate | Apache-2.0 (aggregate) | HOLD: upstream licences mixed, parallel English not normalization pairs |
| diwank/hinglish-dump | 580 MB romanized dump + hinglish_norm subset | labelled MIT | REJECT: hinglishNorm upstream is CC BY-NC-SA; relabelling is not provenance |
| hinglishNorm (GitHub) | 13,494 pairs | CC BY-NC-SA 4.0 | REJECT for redistribution; no direct download |
| L3Cube HingCorpus | 52.9M Twitter sentences | not clearly licence-clean / gated | REJECT: Twitter ToS + access |
| Kaggle Hinglish sets | small, synthetic/reddit scrapes | unclear | REJECT: synthetic or unclear provenance |
| HCSS 1M / synthetic chat sets | 1M claimed | CC-BY-4.0 claimed | REJECT: synthetic generation, not real usage evidence |

Protocol: split first (COMI TN train -> train/dev seed 42, TN test frozen);
variant rules/dictionaries mined from train splits only (COMI train +
Aksharantar train). FineWeb docs are distractors only, never query source.
Queries remain CONSTRUCTED from human normalization, labelled as such.
