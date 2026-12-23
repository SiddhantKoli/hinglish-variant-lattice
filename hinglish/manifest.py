"""Reproducibility manifest: pinned revisions, seeds, file hashes."""
import hashlib, json, os, platform

FILES = ["results/learned_strong.json", "results/dataset_stats.json",
         "results/results_strong.json", "results/graphs_strong.png",
         "../src/tokenizer/hinglish_learned_dict.rs"]


def sha256(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def main():
    manifest = {
        "datasets": {
            "comi_lingua": "0214cb358e59e36da60e01d3d59ddd24df897749",
            "aksharantar": "e418c1fc928d9f5393af33268472cf20c1891be8",
            "fineweb2_hin_latn": "af9c13333eb981300149d5ca60a8e9d659b276b9",
        },
        "seeds": {"split": 42, "queries": 42, "bootstrap": 7},
        "hardware": platform.machine() + " " + platform.python_version(),
        "files": {f: sha256(f) for f in FILES if os.path.exists(f)},
        "commands": ["python3 build_strong_dataset.py",
                     "python3 evaluate_strong.py",
                     "python3 graphs_strong.py",
                     "python3 gen_rust_dict.py",
                     "python3 check_rust_parity.py",
                     "cargo test --lib hinglish"],
    }
    json.dump(manifest, open("results/manifest.json", "w"), indent=2)
    print(json.dumps(manifest, indent=2))


if __name__ == "__main__":
    main()
