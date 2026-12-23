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
