"""Strong-dataset loaders (see DATASET_AUDIT.md for licence verdicts).

Sources, all pinned + licence-checked:
- COMI-LINGUA (CC-BY-4.0): TN all 3 annotators, MLI/MT extra sentences.
- Aksharantar Hindi (CC-BY manual / CC0 mined): transliteration lexicon.
- FineWeb-2 hin_Latn (ODC-BY): Roman-Hindi web documents (distractors).

Protocol: dictionaries mined from TRAIN splits only; TN test frozen;
FineWeb/Aksharantar-test never used for mining. Raw downloads go to
data/ (gitignored, not redistributed); only derived mappings/results
are committed, with attribution.
"""
import csv, os, re, urllib.request
from collections import Counter, defaultdict

COMI_REVISION = "0214cb358e59e36da60e01d3d59ddd24df897749"
COMI_BASE = f"https://huggingface.co/datasets/LingoIITGN/COMI-LINGUA/resolve/{COMI_REVISION}/"
TOKEN_RE = re.compile(r"[a-z0-9]+")
DEVANAGARI_RE = re.compile(r"[\u0900-\u097F]")


def tokenize(text):
    return TOKEN_RE.findall(text.lower())


def is_roman(text, min_alpha=10):
    """Mostly-Latin sentence: enough Latin letters, little Devanagari."""
    latin = sum(c.isascii() and c.isalpha() for c in text)
    deva = len(DEVANAGARI_RE.findall(text))
    return latin >= min_alpha and deva <= max(2, latin // 10)


def _download(url, path):
    os.makedirs(os.path.dirname(path), exist_ok=True)
    if not os.path.exists(path):
        print("downloading", url)
        urllib.request.urlretrieve(url, path)
    return path


def download_comi(files=("TN_train.csv", "TN_test.csv", "MLI_train.csv", "MT_train.csv"),
                  data_dir="data"):
    return {f: _download(COMI_BASE + f, os.path.join(data_dir, f)) for f in files}


def load_tn_all_annotators(path):
    """[(original, [norm1, norm2, norm3])] keeping every human version."""
    csv.field_size_limit(10 ** 7)
    out = []
    for r in csv.DictReader(open(path, encoding="utf-8", errors="replace")):
        orig = (r.get("Sentences") or "").strip()
        norms = [(r.get(f"Annotated by: Annotator {i}") or "").strip() for i in (1, 2, 3)]
        norms = [n for n in norms if n]
        if orig and norms:
            out.append((orig, norms))
    return out


def load_mli_sentences(path):
    """Real code-mixed sentences (Roman-filtered) from MLI train."""
    csv.field_size_limit(10 ** 7)
    out = []
    for r in csv.DictReader(open(path, encoding="utf-8", errors="replace")):
        s = (r.get("Sentences") or "").strip()
        if s and is_roman(s):
            out.append(s)
    return out


def load_mt_roman_hindi(path):
    """Human Romanized-Hindi translations (annotator 1) from MT train."""
    csv.field_size_limit(10 ** 7)
    out = []
    for r in csv.DictReader(open(path, encoding="utf-8", errors="replace")):
        s = (r.get("Annotator_1_RH_translation") or "").strip()
        if s and is_roman(s):
            out.append(s)
    return out


def aligned_changes(original, normalized):
    ot, nt = tokenize(original), tokenize(normalized)
    if len(ot) != len(nt):
        return []
    return [(x, y) for x, y in zip(ot, nt) if x != y and x.isalpha() and y.isalpha()]


def mine_variants_multi(train_rows, min_count=2):
    """Variant dictionary from ALL annotators of TRAIN rows only.

    train_rows: [(original, [norm, ...])]. Each annotator version is an
    independent human normalization, so a spelling pair seen by 2+
    annotators is stronger evidence than annotator-1 alone.
    Returns (learned {w: [(v,p)]}, learned_map {w: canonical}, stats).
    """
    fwd = defaultdict(Counter)
    pairs_seen = 0
    for orig, norms in train_rows:
        for norm in norms:
            for x, y in aligned_changes(orig, norm):
                fwd[x][y] += 1
                pairs_seen += 1
    learned, learned_map = defaultdict(dict), {}
    for x, counter in fwd.items():
        total = sum(counter.values())
        best, best_n = counter.most_common(1)[0]
        if best_n >= min_count:
            learned_map[x] = best
        for y, n in counter.items():
            if n < min_count:
                continue
            p = round(0.5 + 0.5 * n / (total + 1), 4)
            learned[x][y] = max(learned[x].get(y, 0), p)
            learned[y][x] = max(learned[y].get(x, 0), p)
    learned = {w: sorted(v.items(), key=lambda kv: -kv[1]) for w, v in learned.items()}
    stats = {"train_rows": len(train_rows), "annotator_versions":
             sum(len(n) for _, n in train_rows), "aligned_change_pairs": pairs_seen,
             "learned_words": len(learned), "normalization_map": len(learned_map)}
    return learned, learned_map, stats


AKSHARANTAR_REVISION = "e418c1fc928d9f5393af33268472cf20c1891be8"
AKSHARANTAR_URL = ("https://huggingface.co/datasets/ai4bharat/Aksharantar/resolve/"
                   f"{AKSHARANTAR_REVISION}/hin.zip")


def download_aksharantar(data_dir="data"):
    return _download(AKSHARANTAR_URL, os.path.join(data_dir, "hin.zip"))


def iter_aksharantar_train(zip_path):
    """Stream (native_word, roman_word, source) from hin_train.json only.

    Aksharantar Hindi: ~2.9M transliteration pairs. Train split only --
    valid/test are never read, so no lexicon leakage from held-out data.
    """
    import json, zipfile
    with zipfile.ZipFile(zip_path) as z:
        with z.open("hin_train.json") as f:
            for line in f:
                try:
                    r = json.loads(line)
                except ValueError:
                    continue
                native = (r.get("native word") or "").strip()
                roman = (r.get("english word") or "").strip().lower()
                if native and roman.isalpha() and roman.isascii() and len(roman) >= 3:
                    yield native, roman, r.get("source") or "unknown"


def mine_aksharantar_lexicon(zip_path, max_variants=6, min_group_total=2):
    """External variant lexicon: Roman spellings grouped by native word.

    If the same Devanagari word is transliterated 'nahi' and 'nahin' in
    Aksharantar train, those are attested spelling variants of one word.
    p(v|w) from relative counts within the group, squashed to [0.5, 0.95]
    so corpus evidence competes fairly with rule probabilities under B.
    Returns (learned {w: [(v,p)]}, stats).
    """
    groups = defaultdict(Counter)
    sources = Counter()
    rows = 0
    for native, roman, source in iter_aksharantar_train(zip_path):
        groups[native][roman] += 1
        sources[source] += 1
        rows += 1
    learned = defaultdict(dict)
    multi = 0
    for counter in groups.values():
        if len(counter) < 2 or sum(counter.values()) < min_group_total:
            continue
        multi += 1
        top = counter.most_common(max_variants)
        total = sum(counter.values())
        for w, cw in top:
            for v, cv in top:
                if v != w:
                    p = round(0.5 + 0.45 * cv / total, 4)
                    learned[w][v] = max(learned[w].get(v, 0), p)
    learned = {w: sorted(v.items(), key=lambda kv: -kv[1])[:max_variants]
               for w, v in learned.items()}
    stats = {"aksharantar_train_rows": rows, "native_word_groups": len(groups),
             "multi_spelling_groups": multi, "lexicon_words": len(learned),
             "sources": dict(sources.most_common())}
    return learned, stats


def merge_learned(*dicts):
    """Merge learned variant dicts; per (w,v) keep max p, sort desc."""
    merged = defaultdict(dict)
    for d in dicts:
        for w, variants in d.items():
            for v, p in variants:
                if v != w:
                    merged[w][v] = max(merged[w].get(v, 0), p)
    return {w: sorted(v.items(), key=lambda kv: -kv[1]) for w, v in merged.items()}


FINEWEB_REVISION = "af9c13333eb981300149d5ca60a8e9d659b276b9"


def load_fineweb_hin_latn(max_docs=20000, max_chars=500, cache="data/fineweb_hin_latn.jsonl"):
    """Roman-Hindi web docs (FineWeb-2 hin_Latn, ODC-BY) as distractors.

    Streamed via HF datasets-server rows API (97,024 train docs total),
    cached to data/ (gitignored). Docs truncated to max_chars so length
    does not dominate BM25 vs sentence-length gold docs. Quality note:
    raw web text incl. spam/adult pages -- used ONLY as distractor
    documents, never as queries or variant-mining source.
    """
    import json, urllib.parse
    if os.path.exists(cache):
        docs = [json.loads(l)["text"] for l in open(cache, encoding="utf-8")]
        return docs[:max_docs]
    docs, offset = [], 0
    while len(docs) < max_docs:
        q = urllib.parse.urlencode({"dataset": "HuggingFaceFW/fineweb-2",
                                    "config": "hin_Latn", "split": "train",
                                    "offset": offset, "length": 100})
        with urllib.request.urlopen(
                "https://datasets-server.huggingface.co/rows?" + q, timeout=60) as r:
            page = json.load(r)
        if not page["rows"]:
            break
        for row in page["rows"]:
            text = " ".join((row["row"].get("text") or "").split())[:max_chars]
            if len(text) >= 80 and is_roman(text, min_alpha=40):
                docs.append(text)
        offset += 100
        if offset % 5000 == 0:
            print(f"fineweb offset {offset} kept {len(docs)}")
    docs = list(dict.fromkeys(docs))[:max_docs]
    os.makedirs(os.path.dirname(cache), exist_ok=True)
    with open(cache, "w", encoding="utf-8") as f:
        for d in docs:
            f.write(json.dumps({"text": d}, ensure_ascii=False) + "\n")
    return docs
