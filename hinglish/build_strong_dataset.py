"""Build strong combined lexicon + dataset statistics.

COMI-LINGUA TN (3 annotators, train only) + Aksharantar Hindi train
lexicon, merged. Split: TN train -> train/dev seed 42 (same as v1),
TN test frozen. Outputs results/learned_strong.json + dataset_stats.json.
"""
import json, os, random
from collections import Counter
from data_strong import (AKSHARANTAR_REVISION, COMI_REVISION, FINEWEB_REVISION,
                         download_aksharantar, download_comi, load_mli_sentences,
                         load_mt_roman_hindi, load_tn_all_annotators,
                         merge_learned, mine_aksharantar_lexicon,
                         mine_variants_multi, tokenize)


def split_train_dev(rows, seed=42, dev_frac=0.1):
    idx = list(range(len(rows)))
    random.Random(seed).shuffle(idx)
    n_dev = int(len(rows) * dev_frac)
    return [rows[i] for i in idx[n_dev:]], [rows[i] for i in idx[:n_dev]]


def main():
    download_comi()
    train_all = load_tn_all_annotators("data/TN_train.csv")
    test = load_tn_all_annotators("data/TN_test.csv")
    train, dev = split_train_dev(train_all)
    comi_learned, learned_map, comi_stats = mine_variants_multi(train)
    print("COMI multi-annotator:", comi_stats)

    zip_path = download_aksharantar()
    ak_learned, ak_stats = mine_aksharantar_lexicon(zip_path)
    print("Aksharantar:", ak_stats)

    merged_full = merge_learned(comi_learned, ak_learned)
    # Prune to words attested in COMI train (originals + normalizations):
    # external-lexicon entries for unseen words cannot affect retrieval
    # here and mostly add mined noise. Train-derived vocab, no test use.
    train_vocab = set()
    for orig, norms in train:
        train_vocab.update(tokenize(orig))
        for n in norms:
            train_vocab.update(tokenize(n))
    merged = {w: v for w, v in merged_full.items() if w in train_vocab}
    overlap = len(set(comi_learned) & set(ak_learned))
    print(f"merged words {len(merged)} overlap {overlap}")

    mli = load_mli_sentences("data/MLI_train.csv")
    mt = load_mt_roman_hindi("data/MT_train.csv")
    vocab = Counter()
    for orig, _ in train:
        vocab.update(set(tokenize(orig)))
    stats = {
        "sources": {
            "comi_lingua": {"revision": COMI_REVISION, "licence": "CC-BY-4.0",
                            "tn_train_rows": len(train_all), "tn_test_rows": len(test),
                            "train_split": len(train), "dev_split": len(dev),
                            "mli_roman_sentences": len(mli),
                            "mt_roman_hindi_sentences": len(mt), **comi_stats},
            "aksharantar_hindi": {"revision": AKSHARANTAR_REVISION,
                                  "licence": "CC-BY manual / CC0 mined", **ak_stats},
            "fineweb2_hin_latn": {"revision": FINEWEB_REVISION, "licence": "ODC-BY",
                                  "total_train_docs": 97024,
                                  "use": "distractor documents only"},
        },
        "merged_lexicon_words_full": len(merged_full),
        "merged_lexicon_words_pruned_train_vocab": len(merged),
        "comi_aksharantar_word_overlap": overlap,
        "train_vocab_types": len(vocab),
        "protocol": "dictionaries from train splits only; TN test frozen; "
                    "queries constructed from human normalization, labelled",
    }
    os.makedirs("results", exist_ok=True)
    prune = lambda d: {w: v for w, v in d.items() if w in train_vocab}
    json.dump({"source": "COMI-LINGUA TN train (3 annotators) + Aksharantar Hindi train",
               "learned": merged, "comi_learned": prune(comi_learned),
               "aksharantar_learned": prune(ak_learned), "learned_map": learned_map},
              open("results/learned_strong.json", "w"), ensure_ascii=False,
              separators=(",", ":"), sort_keys=True)
    json.dump(stats, open("results/dataset_stats.json", "w"), indent=2, ensure_ascii=False)
    for w in ["nhi", "acha", "barish", "gana", "chahiye", "bahut"]:
        print(w, "->", merged.get(w, [])[:5])
    print("saved results/learned_strong.json, results/dataset_stats.json")


if __name__ == "__main__":
    main()
