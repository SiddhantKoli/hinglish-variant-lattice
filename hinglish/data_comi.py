"""Public Hinglish data: COMI-LINGUA TN split (HuggingFace).

Dataset: LingoIITGN/COMI-LINGUA, licence CC-BY-4.0 (dataset card),
pinned revision below. TN = text normalization: each row is a real
Roman-Hinglish sentence ("Sentences") with human-normalized versions
("Annotated by: Annotator 1..3"). It is NOT a search benchmark: we
construct queries from the human normalization (see evaluate_real.py)
and label them as constructed queries over real documents.

Protocol (BASE_PROMPT): TN_train is split seed-fixed into train/dev;
TN_test is the test set. Variant dictionary and normalization map are
mined from TRAIN ONLY. Rules/dict are never built from dev/test.
Raw CSVs are downloaded to data/ (gitignored, CC-BY-4.0 attribution in
README); only train-derived word mappings are committed.
"""
import csv, json, os, random, re, urllib.request
from collections import Counter, defaultdict

REVISION = "0214cb358e59e36da60e01d3d59ddd24df897749"
BASE = f"https://huggingface.co/datasets/LingoIITGN/COMI-LINGUA/resolve/{REVISION}/"
FILES = ["TN_train.csv", "TN_test.csv"]
TOKEN_RE = re.compile(r"[a-z0-9]+")


def tokenize(text):
    return TOKEN_RE.findall(text.lower())


def download(data_dir="data"):
    os.makedirs(data_dir, exist_ok=True)
    for f in FILES:
        path = os.path.join(data_dir, f)
        if not os.path.exists(path):
            print("downloading", f)
            urllib.request.urlretrieve(BASE + f, path)
    return data_dir


def load_pairs(path):
    """[(original, normalized_annotator1)] with both non-empty."""
    csv.field_size_limit(10 ** 7)
    rows = list(csv.DictReader(open(path, encoding="utf-8", errors="replace")))
    return [(r["Sentences"].strip(), r["Annotated by: Annotator 1"].strip())
            for r in rows if r["Sentences"].strip() and r["Annotated by: Annotator 1"].strip()]


def split_train_dev(pairs, seed=42, dev_frac=0.1):
    idx = list(range(len(pairs)))
    random.Random(seed).shuffle(idx)
    n_dev = int(len(pairs) * dev_frac)
    dev = [pairs[i] for i in idx[:n_dev]]
    train = [pairs[i] for i in idx[n_dev:]]
    return train, dev


def aligned_changes(original, normalized):
    """Token pairs (orig, norm) where they differ. Only when token counts
    match, so alignment is unambiguous (stated limitation)."""
    ot, nt = tokenize(original), tokenize(normalized)
    if len(ot) != len(nt):
        return []
    return [(x, y) for x, y in zip(ot, nt) if x != y]


def mine_variants(train_pairs, min_count=2):
    """Learned variant dictionary + normalization map from TRAIN only.

    learned[w] = [(variant, p), ...] both directions (variant->canonical
    and canonical->variant), p = smoothed share of that mapping among
    all changes involving w. learned_map[w] = most frequent canonical.
    """
    fwd = defaultdict(Counter)   # original -> normalized
    for orig, norm in train_pairs:
        for x, y in aligned_changes(orig, norm):
            if x.isalpha() and y.isalpha():
                fwd[x][y] += 1
    learned = defaultdict(dict)
    learned_map = {}
    for x, counter in fwd.items():
        total = sum(counter.values())
        best, best_n = counter.most_common(1)[0]
        if best_n >= min_count:
            learned_map[x] = best
        for y, n in counter.items():
            if n < min_count:
                continue
            p = n / (total + 1)          # variant -> canonical
            learned[x][y] = max(learned[x].get(y, 0), round(0.5 + 0.5 * p, 4))
            learned[y][x] = max(learned[y].get(x, 0), round(0.5 + 0.5 * p, 4))
    learned = {w: sorted(v.items(), key=lambda kv: -kv[1]) for w, v in learned.items()}
    return learned, learned_map


def save_learned(learned, learned_map, path="results/learned_variants.json"):
    os.makedirs(os.path.dirname(path), exist_ok=True)
    json.dump({"source": "COMI-LINGUA TN train split only (CC-BY-4.0)",
               "revision": REVISION, "learned": learned, "learned_map": learned_map},
              open(path, "w"), ensure_ascii=False, indent=1, sort_keys=True)


if __name__ == "__main__":
    download()
    train_all = load_pairs("data/TN_train.csv")
    test = load_pairs("data/TN_test.csv")
    train, dev = split_train_dev(train_all)
    learned, learned_map = mine_variants(train)
    save_learned(learned, learned_map)
    print(f"train {len(train)} dev {len(dev)} test {len(test)}")
    print(f"learned words {len(learned)} normalization map {len(learned_map)}")
    for w in ["nhi", "me", "acha", "barish", "gana"]:
        print(w, "->", learned.get(w, [])[:4], "| map:", learned_map.get(w))
