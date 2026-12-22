import json,time,statistics,random,platform
from hinglish_search import BM25Index,QueryVariantIndex
from baselines import FuzzyIndex,CharNgramIndex,PhoneticIndex
# SYNTHETIC labelled eval. hinglishNorm (CC BY-NC-SA 4.0 per paper) is a
# normalization corpus, not a search benchmark, and no direct download was
# found; these templated docs/queries must not be quoted as corpus results.
# Split: seed-fixed generation; rules were written generally, not from test items,
# but respelling map overlaps rule families -> optimistic, stated in README.
random.seed(42)
SUBJ=["ladka","ladki","dost","bhai","maa","teacher","bachcha","aadmi"]; PLACE=["ghar","school","bazaar","gaon","sheher","daftar","park","dukaan"]
ACT=["gaya","aya","khela","padha","soya","dauda","baitha","khada"]; THING=["gaana","kitaab","chai","paani","khana","chhata","baarish","mausam"]
QUAL=["accha","bahut","theek","tez","thanda","garam","jaldi","nahi"]
RESPELL={"gaana":"gana","kitaab":"kitab","chai":"chaai","paani":"pani","chhata":"chata","baarish":"barish","accha":"acha","bahut":"bht","theek":"thk","nahi":"nhi","gaya":"gya","aya":"aaya","bazaar":"bazar","gaon":"gao","dukaan":"dukan","bachcha":"bacha","aadmi":"admi","mausam":"mosam"}
docs=[];queries=[];gold=[]
for i in range(200):
    s,p,a,t,q=[random.choice(x) for x in (SUBJ,PLACE,ACT,THING,QUAL)]
    docs.append(f"{s} {p} {a} {t} {q} hai"); queries.append(" ".join(RESPELL.get(w,w) for w in (t,q))); gold.append(i)
def evaluate(idx):
    per=[];lat=[]
    for q,g in zip(queries,gold):
        t0=time.perf_counter();res=idx.search(q,10);lat.append((time.perf_counter()-t0)*1000)
        per.append((1.0 if g in res[:5] else 0,1.0 if g in res[:10] else 0,1/(res.index(g)+1) if g in res else 0))
    n=len(per); rng=random.Random(7); boots=[]
    for _ in range(1000):
        sample=[per[rng.randrange(n)] for _ in range(n)]; boots.append(sum(x[0] for x in sample)/n)
    boots.sort()
    return {"recall@5":round(sum(x[0] for x in per)/n,4),"recall@5_ci95":[round(boots[25],4),round(boots[974],4)],
      "recall@10":round(sum(x[1] for x in per)/n,4),"mrr":round(sum(x[2] for x in per)/n,4),
      "latency_p50_ms":round(statistics.median(lat),4),"latency_p95_ms":round(sorted(lat)[int(.95*n)-1],4),
      "index_postings":idx.index_terms,"vocab":idx.vocab}
# B definition: max variants per query term INCLUDING identity; total query
# expansion <= B * |query terms|. Index lattice: postings multiply ~B.
systems={"plain_bm25":BM25Index(docs,"plain"),"index_normalization":BM25Index(docs,"normalize"),
 "phonetic":PhoneticIndex(docs),"fuzzy_ed2_cap8":FuzzyIndex(docs,2,8),"char_ngram3":CharNgramIndex(docs,3)}
for B in [1,2,4,8]:
    systems[f"index_lattice_B{B}"]=BM25Index(docs,"variant",budget=B)
    systems[f"query_lattice_B{B}"]=QueryVariantIndex(docs,budget=B)
results={name:evaluate(idx) for name,idx in systems.items()}
base=results["plain_bm25"]["index_postings"]
for m in results.values(): m["blowup"]=round(m["index_postings"]/base,3)
meta={"data":"synthetic templated, seed 42, 200 docs/queries","hardware":platform.machine()+" "+platform.python_version(),
 "B_definition":"variants per term incl identity; query expansion <= B*terms; index postings ~B x",
 "hinglishNorm":"CC BY-NC-SA 4.0 per paper; not used - no direct download found; not a search benchmark"}
json.dump({"meta":meta,"results":results},open("results/results.json","w"),indent=2)
for k,v in results.items(): print(k,v)
import matplotlib;matplotlib.use("Agg");import matplotlib.pyplot as plt
Bs=[1,2,4,8];fig,ax=plt.subplots(1,3,figsize=(12,3.5))
for pref,lab in [("index_lattice","index lattice"),("query_lattice","query lattice")]:
    ax[0].plot(Bs,[results[f"{pref}_B{b}"]["recall@5"] for b in Bs],"o-",label=lab)
    ax[2].plot(Bs,[results[f"{pref}_B{b}"]["latency_p95_ms"] for b in Bs],"o-",label=lab)
for name in ["plain_bm25","index_normalization","phonetic","fuzzy_ed2_cap8","char_ngram3"]:
    ax[0].axhline(results[name]["recall@5"],ls="--",lw=1,label=name)
ax[0].set_xlabel("Budget B");ax[0].set_ylabel("Recall@5");ax[0].legend(fontsize=6);ax[0].set_title("Recall vs budget (synthetic)")
ax[1].scatter([v["blowup"] for v in results.values()],[v["recall@5"] for v in results.values()])
for k,v in results.items(): ax[1].annotate(k,(v["blowup"],v["recall@5"]),fontsize=5)
ax[1].set_xlabel("Index blow-up");ax[1].set_ylabel("Recall@5");ax[1].set_title("Matched-cost view")
ax[2].set_xlabel("Budget B");ax[2].set_ylabel("p95 latency ms");ax[2].legend(fontsize=7);ax[2].set_title("Latency vs budget")
plt.tight_layout();plt.savefig("results/graphs.png",dpi=150);print("graphs saved")
