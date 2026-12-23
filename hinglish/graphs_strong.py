"""Graphs from results/results_strong.json: recall vs blow-up/latency,
source ablation, FineWeb scale effect."""
import json
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

r = json.load(open("results/results_strong.json"))
test, scale = r["test"], r["scale_fineweb20k"]

fig, axes = plt.subplots(1, 3, figsize=(15, 4.5))
ax = axes[0]
for name, m in test.items():
    ax.scatter(m["blowup"], m["recall@5"])
    ax.annotate(name.replace("_lattice", "").replace("_merged", ""),
                (m["blowup"], m["recall@5"]), fontsize=6)
ax.set_xlabel("index blow-up (x plain postings)")
ax.set_ylabel("Recall@5")
ax.set_title("Strong test: recall vs index cost")

ax = axes[1]
names = list(test)
ax.barh(names, [test[n]["latency_p95_ms"] for n in names])
ax.set_xlabel("p95 latency ms (Python)")
ax.set_title("Latency by system")
ax.tick_params(labelsize=6)

ax = axes[2]
abl = ["index_lattice_B4_rules_only", "index_lattice_B4_aksharantar_only",
       "index_lattice_B4_comi_only", "index_lattice_B4_merged"]
ax.bar([a.replace("index_lattice_B4_", "") for a in abl],
       [test[a]["recall@5"] for a in abl])
ax.set_ylabel("Recall@5")
ax.set_title("Variant-source ablation (B4)")
ax.tick_params(labelsize=7)

fig.tight_layout()
fig.savefig("results/graphs_strong.png", dpi=150)
print("saved results/graphs_strong.png")
print("scale:", {k: v["recall@5"] for k, v in scale.items()})
