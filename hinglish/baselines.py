import math
from collections import Counter, defaultdict
from hinglish_search import BM25Index, tokenize, normalize_token, variant_lattice

def edit_distance(a,b,cap=2):
    if abs(len(a)-len(b))>cap: return cap+1
    prev=list(range(len(b)+1))
    for i,ca in enumerate(a,1):
        cur=[i]+[0]*len(b)
        for j,cb in enumerate(b,1):
            cur[j]=min(prev[j]+1,cur[j-1]+1,prev[j-1]+(ca!=cb))
        prev=cur
    return prev[-1]

class FuzzyIndex(BM25Index):
    """Tantivy-style fuzzy term expansion: vocab terms within edit distance, capped."""
    def __init__(self,docs,max_dist=2,cap=8):
        super().__init__(docs,"plain"); self.max_dist=max_dist; self.cap=cap; self.mode="fuzzy"
    def search(self,query,k=10):
        scores=Counter()
        for w in tokenize(query):
            cand=sorted(((edit_distance(w,v,self.max_dist),v) for v in self.postings),key=lambda x:x[0])
            terms=[(v,1.0/(1+d)) for d,v in cand if d<=self.max_dist][:self.cap]
            best={}
            for v,p in terms:
                idf=self._idf(v)
                for doc_id,tf in self.postings.get(v,{}).items():
                    dl=len(self.doc_tokens[doc_id]); s=idf*(tf*2.2)/(tf+1.2*(0.25+0.75*dl/self.avgdl))*p
                    best[doc_id]=max(best.get(doc_id,0),s)
            for d,s in best.items(): scores[d]+=s
        return [d for d,_ in scores.most_common(k)]

def char_ngrams(w,n=3):
    s=f"#{w}#"; return [s[i:i+n] for i in range(len(s)-n+1)]

class CharNgramIndex:
    def __init__(self,docs,n=3):
        self.docs=docs; self.n=n; self.postings=defaultdict(dict); self.df=Counter(); self.doc_len=[]
        for i,doc in enumerate(docs):
            grams=[]
            for w in tokenize(doc): grams+=char_ngrams(w,n)
            self.doc_len.append(len(grams))
            for g,c in Counter(grams).items(): self.df[g]+=1; self.postings[g][i]=c
        self.N=len(docs); self.avgdl=sum(self.doc_len)/self.N; self.index_terms=sum(len(v) for v in self.postings.values()); self.vocab=len(self.postings)
    def search(self,query,k=10):
        scores=Counter()
        for w in tokenize(query):
            for g in char_ngrams(w,self.n):
                df=self.df.get(g,0)
                if not df: continue
                idf=math.log(1+(self.N-df+0.5)/(df+0.5))
                for doc_id,tf in self.postings[g].items():
                    dl=self.doc_len[doc_id]; scores[doc_id]+=idf*(tf*2.2)/(tf+1.2*(0.25+0.75*dl/self.avgdl))
        return [d for d,_ in scores.most_common(k)]

def phonetic(w):
    w=w.replace("ph","f").replace("sh","s").replace("z","j").replace("v","w")
    w=w.replace("aa","a").replace("ee","i").replace("oo","u")
    out=""
    for ch in w:
        if not out or out[-1]!=ch: out+=ch
    return out.replace("h","")

class PhoneticIndex(BM25Index):
    def __init__(self,docs):
        # index-time phonetic normalization
        super().__init__([" ".join(phonetic(t) for t in tokenize(d)) for d in docs],"plain"); self.mode="phonetic"
    def search(self,query,k=10):
        return super().search(" ".join(phonetic(t) for t in tokenize(query)),k)
