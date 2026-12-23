"""Parity: embedded Rust dictionary == Python learned_strong.json (p>=0.85)."""
import json, re

lex = json.load(open("results/learned_strong.json"))["learned"]
expected = {}
for w, variants in lex.items():
    keep = [(v, round(p, 4)) for v, p in variants if p >= 0.85][:3]
    if keep and w.isascii() and w.isalpha():
        expected[w] = keep

rust = open("../src/tokenizer/hinglish_learned_dict.rs").read()
found = {}
for w, body in re.findall(r'^\s+\("([a-z]+)", &\[(.*)\]\),$', rust, re.M):
    found[w] = [(v, float(p)) for v, p in
                re.findall(r'\("([a-z]+)", ([0-9.]+)\)', body)]

assert found == expected, (
    f"parity mismatch: rust {len(found)} vs python {len(expected)}, "
    f"only-rust {sorted(set(found)-set(expected))[:5]}, "
    f"only-python {sorted(set(expected)-set(found))[:5]}")
print(f"parity OK: {len(found)} words, "
      f"{sum(len(v) for v in found.values())} variants")
