"""Budget-constrained Hinglish variant-lattice search prototype.
Built as a research prototype to sit on top of Tantivy (MIT, quickwit-oss).
Only variant generation / ranking / evaluation here are original work.
"""
import json, math, re
from collections import Counter, defaultdict

TOKEN_RE = re.compile(r"[a-z0-9]+")
SHORT_FORMS = {"nhi":"nahi","nahin":"nahi","nai":"nahi","gya":"gaya","kyaa":"kya","h":"hai","tha":"tha","bht":"bahut","accha":"accha","acha":"accha","theek":"thik","thk":"thik"}
# canonical single-normalization guesses (baseline)
CANON = {"nahin":"nahi","nhi":"nahi","nai":"nahi","acha":"accha","barish":"baarish","chata":"chhata","gana":"gaana","gya":"gaya","theek":"thik","bht":"bahut"}

def tokenize(text): return TOKEN_RE.findall(text.lower())

def parse_query(query):
    """Split a search-box query into free terms and quoted phrases.

    ``'"school jana" kal'`` becomes terms ``["kal"]`` and phrases
    ``[["school", "jana"]]``. A phrase must occur in that word order
    (spelling variants allowed); free terms only add BM25 score.
    An unmatched quote is an error rather than a silent guess, so a
    typo in the query cannot quietly become a different search.
    Outside quotes, `+term` is required, `-term` is excluded,
    `term*` is a prefix wildcard, `~term` is fuzzy, `a|b` is an
    either-or group and `term^2` boosts a term, like a search box.
    """
    if query.count('"') % 2:
        raise ValueError('unmatched " in query')
    phrases = []
    terms, required, excluded, wildcards = [], [], [], []
    fuzzy, or_groups, boosts = [], [], {}
    field_terms = {}
    for index, part in enumerate(query.split('"')):
        if index % 2:
            tokens = tokenize(part)
            if tokens:
                phrases.append(tokens)
            continue
        for raw in part.split():
            prefix, body = raw[:1], raw[1:]
            if prefix in "+-" and tokenize(body):
                (required if prefix == "+" else excluded).extend(
                    tokenize(body))
            elif raw.endswith("*") and tokenize(raw[:-1]):
                wildcards.extend(tokenize(raw[:-1]))
            elif ":" in raw and tokenize(raw.split(":",1)[1]):
                field, _sep, value = raw.partition(":")
                field_terms.setdefault(field.lower(), []).extend(
                    tokenize(value))
            elif prefix == "~" and tokenize(body):
                fuzzy.extend(tokenize(body))
            elif "|" in raw and len(tokenize(raw.replace("|", " "))) > 1:
                or_groups.append(tokenize(raw.replace("|", " ")))
            elif "^" in raw:
                word, _sep, weight = raw.partition("^")
                tokens = tokenize(word)
                try:
                    value = float(weight)
                except ValueError:
                    value = 1.0
                if tokens and value > 0:
                    terms.extend(tokens)
                    boosts[tokens[0]] = value
                else:
                    terms.extend(tokenize(raw))
            else:
                terms.extend(tokenize(raw))
    return {"terms": terms, "phrases": phrases,
            "required_terms": required, "excluded_terms": excluded,
            "wildcard_terms": wildcards, "fuzzy_terms": fuzzy,
            "or_groups": or_groups, "boosts": boosts,
            "field_terms": field_terms}


def edit_distance(a, b):
    """Levenshtein distance between two tokens (insert/delete/substitute).

    Used only to rank spelling suggestions; the lattice probabilities
    stay the ranking signal for search itself.
    """
    if a == b:
        return 0
    previous = list(range(len(b) + 1))
    for i, ca in enumerate(a, 1):
        current = [i]
        for j, cb in enumerate(b, 1):
            current.append(min(previous[j] + 1, current[j - 1] + 1,
                               previous[j - 1] + (ca != cb)))
        previous = current
    return previous[-1]

def phonetic_key(word):
    """Coarse Hinglish sound key: gaana/gana and baarish/barish collide.

    Only a suggestion-ranking signal, never a search term by itself,
    so its collisions (the known short-token problem) cannot hurt
    ranking; they only nudge did-you-mean ordering.
    """
    key = word.lower()
    for long, short in [("chh", "ch"), ("ph", "f"), ("sh", "s"),
                        ("aa", "a"), ("ee", "i"), ("oo", "u"),
                        ("v", "w"), ("z", "j")]:
        key = key.replace(long, short)
    key = re.sub(r"([bcdfgjkpst])h", r"\1", key)
    key = re.sub(r"(.)\1+", r"\1", key)
    if key.endswith("a") and len(key) > 3:
        key = key[:-1]
    return key

def _variants_raw(w):
    out={}
    def add(v,p):
        if v and v!=w: out[v]=max(out.get(v,0),p)
    if w in SHORT_FORMS: add(SHORT_FORMS[w],0.95)
    if w in CANON: add(CANON[w],0.9)
    # vowel length
    for a,b,p in [("aa","a",.8),("a","aa",.55),("ee","i",.75),("i","ee",.45),("oo","u",.7),("u","oo",.4)]:
        if a in w: add(w.replace(a,b,1),p)
    # h insertion/deletion after consonants / chh, bh etc.
    if "h" in w: add(w.replace("h","",1),.65)
    for c in "bcdfgjkpst":
        if w.startswith(c) and not w.startswith(c+"h"): add(c+"h"+w[1:],.5)
    # doubled letters collapse / expand
    m=re.search(r"(.)\1",w)
    if m: add(w[:m.start()]+w[m.start()+1:],.7)
    else:
        for i,ch in enumerate(w):
            if ch in "bcdfglmnprst": add(w[:i]+ch+w[i:],.35); break
    # z/j, f/ph, v/w, s/sh
    for a,b,p in [("z","j",.6),("j","z",.45),("ph","f",.7),("f","ph",.5),("v","w",.55),("w","v",.55),("sh","s",.6)]:
        if a in w: add(w.replace(a,b,1),p)
    # final vowel drop / n drop (nahin->nahi handled, gaya->gya via short forms reverse)
    if w.endswith("n") and len(w)>3: add(w[:-1],.6)
    if w.endswith("a") and len(w)>3: add(w[:-1],.35)
    return out

_LATTICE_CACHE = {}


def variant_lattice(w, budget=4, learned=None, source="both"):
    """V(w) = {(v,p)} including identity p=1, capped at budget total.

    learned: optional {word: [(variant, p), ...]} mined from a public
    corpus TRAIN split only (see data_comi.py). source: rules|learned|both
    (ablation switch). Learned probabilities are corpus frequencies, so
    they compete with rule probabilities for the same budget B.
    """
    if budget<1: raise ValueError("budget>=1")
    cache_key = (w, budget, source) if not learned else None
    if cache_key is not None and cache_key in _LATTICE_CACHE:
        return list(_LATTICE_CACHE[cache_key])
    cand={}
    if source in ("rules","both"): cand.update(_variants_raw(w))
    if source in ("learned","both") and learned:
        for v,p in learned.get(w,[]):
            if v!=w: cand[v]=max(cand.get(v,0),p)
    cand=sorted(cand.items(), key=lambda kv:-kv[1])
    result=[(w,1.0)]+cand[:budget-1]
    if cache_key is not None:
        _LATTICE_CACHE[cache_key]=tuple(result)
    return result

def normalize_token(w, learned_map=None):
    if learned_map and w in learned_map: return learned_map[w]
    return CANON.get(w, SHORT_FORMS.get(w,w))

def load_learned(path):
    """Load a learned variant dictionary saved by the data builders.

    Accepts the results/*.json shape {"learned": {word: [[variant, p],
    ...]}, "learned_map": {...}} or a bare {word: [[variant, p]]} dict.
    Returns (learned, learned_map) ready for BM25Index, with variant
    lists converted back to (variant, probability) tuples.
    """
    with open(path,encoding="utf-8") as handle:
        payload=json.load(handle)
    raw=payload.get("learned",payload) if isinstance(payload,dict) else None
    if not isinstance(raw,dict):
        raise ValueError(f"{path}: no learned variant dictionary found")
    learned={}
    for word,variants in raw.items():
        cleaned=[]
        for variant,probability in variants:
            probability=float(probability)
            if not 0.0<probability<=1.0:
                raise ValueError(
                    f"{path}: probability for {word!r}->{variant!r} "
                    f"must be in (0, 1], got {probability}")
            cleaned.append((variant,probability))
        if cleaned: learned[word]=cleaned
    learned_map=payload.get("learned_map",{}) if isinstance(payload,dict) else {}
    return learned,dict(learned_map)

class BM25Index:
    def __init__(self, docs, mode="plain", budget=4, gamma=1.0, learned=None, source="both", learned_map=None, stopwords=None, synonyms=None):
        if mode not in ("plain","variant","normalize"):
            raise ValueError(f"unknown mode: {mode!r}")
        if budget<1: raise ValueError("budget>=1")
        if gamma<0: raise ValueError("gamma>=0")
        if source not in ("rules","learned","both"):
            raise ValueError(f"unknown source: {source!r}")
        self.docs=list(docs); self.mode=mode; self.budget=budget; self.gamma=gamma
        self.learned=learned; self.source=source; self.learned_map=learned_map
        self.stopwords=set(stopwords or [])
        self.synonyms={k:list(v) for k,v in (synonyms or {}).items()}
        self.doc_tokens=[]; self.df=Counter(); self.postings=defaultdict(dict)
        total=0; self.base_postings=0
        for i,doc in enumerate(docs):
            toks=tokenize(doc); self.base_postings+=len(set(toks))
            if mode=="normalize": toks=[normalize_token(t,self.learned_map) for t in toks]
            if mode=="variant":
                expanded=[]
                for t in toks:
                    for v,p in variant_lattice(t,budget,self.learned,self.source): expanded.append((v,p))
                # weighted tf: sum p for term
                tf=Counter()
                for v,p in expanded: tf[v]+=p
                self.doc_tokens.append(toks); total+=len(toks)
                for v,c in tf.items():
                    self.df[v]+=1; self.postings[v][i]=c
                continue
            self.doc_tokens.append(toks); total+=len(toks)
            for v,c in Counter(toks).items():
                self.df[v]+=1; self.postings[v][i]=c
        self.N=len(docs); self.avgdl=total/max(1,self.N)
        self.document_vocab=Counter(t for toks in self.doc_tokens for t in toks)
        self.index_terms=sum(len(v) for v in self.postings.values())
        self.vocab=len(self.postings)
        # Positional index for phrase search: exact stored token ->
        # {doc_id: [positions]}. One entry per document token, so it
        # adds no variant blow-up; spelling variants are resolved
        # over the distinct vocabulary at query time (see
        # _phrase_candidates), not by expanding every position.
        self.positions={}
        for doc_id,toks in enumerate(self.doc_tokens):
            for position,token in enumerate(toks):
                self.positions.setdefault(token,{}).setdefault(
                    doc_id,[]).append(position)
        self.position_entries=sum(
            len(positions) for per_doc in self.positions.values()
            for positions in per_doc.values())
        self._last_phrase_scan=None
    def stats(self):
        """Index size and configuration, for blow-up reporting."""
        return {
            "documents": self.N,
            "mode": self.mode,
            "budget": self.budget,
            "gamma": self.gamma,
            "vocab": self.vocab,
            "postings": self.index_terms,
            "base_postings": self.base_postings,
            "blowup": (self.index_terms/self.base_postings
                       if self.base_postings else 1.0),
            "avg_doc_len": self.avgdl,
            "document_vocab": len(self.document_vocab),
            "positional_forms": len(self.positions),
            "positional_entries": self.position_entries,
        }
    def phrase_scan_stats(self):
        """What the last phrase search actually touched, or None.

        documents_checked is the candidate set after intersecting
        the positional postings, out of documents_total; the old
        implementation checked every document. vocabulary_checked
        counts distinct document words tested for a variant match,
        which is the remaining per-query cost.
        """
        return (dict(self._last_phrase_scan)
                if self._last_phrase_scan is not None else None)
    def _idf(self,term):
        df=self.df.get(term,0); return math.log(1+(self.N-df+0.5)/(df+0.5)) if df else 0.0
    def _query_terms(self, word):
        """Terms searched for one query word, with variant probabilities.

        Synonyms join at 0.8 weight: a document using the synonym
        still matches, but the exact word the user typed wins ties.
        """
        if self.mode=="normalize":
            terms=[(normalize_token(word,self.learned_map),1.0)]
        elif self.mode=="variant":
            terms=variant_lattice(word,self.budget,self.learned,self.source)
        else:
            terms=[(word,1.0)]
        seen={term for term,_p in terms}
        for synonym in self.synonyms.get(word,[]):
            if synonym not in seen:
                terms.append((synonym,0.8)); seen.add(synonym)
        return terms
    def _term_score(self, term, doc_id, tf, probability):
        """BM25 contribution of one matched variant in one document."""
        idf=self._idf(term)
        dl=len(self.doc_tokens[doc_id])
        length_norm=1.2*(0.25+0.75*dl/self.avgdl) if self.avgdl else 1.2
        score=idf*(tf*2.2)/(tf+length_norm)*(probability**self.gamma)
        return score, idf
    def _contributions(self, query):
        """Best variant match per query term and document.

        Returns {doc_id: [match, ...]} where each match records the query
        term, the variant that actually matched, its probability, IDF,
        weighted term frequency and BM25 contribution. This is the same
        max-over-variants rule used for ranking, kept inspectable so a
        miss can be debugged instead of guessed at.
        """
        by_doc=defaultdict(list)
        for word in tokenize(query):
            if word in self.stopwords:
                continue
            best={}
            for variant,probability in self._query_terms(word):
                for doc_id,tf in self.postings.get(variant,{}).items():
                    score,idf=self._term_score(variant,doc_id,tf,probability)
                    match={
                        "query_term": word,
                        "matched_variant": variant,
                        "probability": probability,
                        "idf": idf,
                        "tf": tf,
                        "score": score,
                    }
                    if doc_id not in best or score>best[doc_id]["score"]:
                        best[doc_id]=match
            for doc_id,match in best.items():
                by_doc[doc_id].append(match)
        return by_doc
    def _ranked(self, query):
        """(doc_id, score, matches) sorted by score, then doc_id.

        The doc_id tie-break keeps equal scores deterministic across
        runs and Python versions, which the evaluation tables rely on.
        """
        ranked=[]
        for doc_id,matches in self._contributions(query).items():
            ranked.append((doc_id,sum(m["score"] for m in matches),matches))
        ranked.sort(key=lambda item:(-item[1],item[0]))
        return ranked
    def suggest_terms(self, word, limit=3, max_distance=2):
        """Did-you-mean spellings for one term, from real document words.

        Candidates must be words that actually occur in the documents,
        never invented lattice forms. Ranking mixes the lattice
        probability p(candidate|word) with edit distance, so a known
        Hinglish respelling (gana -> gaana) beats a merely close word.
        Each suggestion keeps its distance, lattice probability and
        document frequency visible, like the explain trace does.
        """
        if limit < 1:
            raise ValueError("limit>=1")
        if max_distance < 0:
            raise ValueError("max_distance>=0")
        word = word.lower()
        lattice = dict(variant_lattice(word, max(self.budget, 8),
                                        self.learned, self.source))
        suggestions = []
        for candidate, frequency in self.document_vocab.items():
            if candidate == word:
                continue
            distance = edit_distance(word, candidate)
            probability = lattice.get(candidate, 0.0)
            same_sound = phonetic_key(candidate) == phonetic_key(word)
            if distance > max_distance and not probability and not same_sound:
                continue
            suggestions.append({
                "term": candidate,
                "distance": distance,
                "lattice_probability": probability,
                "same_phonetic_key": same_sound,
                "document_frequency": frequency,
                "score": (probability + 1.0 / (1 + distance)
                          + (0.25 if same_sound else 0.0)),
            })
        suggestions.sort(key=lambda item: (-item["score"], item["distance"],
                                          item["term"]))
        return suggestions[:limit]
    def segment_token(self, word, max_parts=3):
        """Split a joined token into real document words, if possible.

        Joined words were a named failure pattern (FAILURES.md): a
        query term like `nahiaya` matches nothing, but `nahi aya` does.
        Dynamic programming over document vocabulary, scoring splits by
        word frequency with a penalty per extra part so a single real
        word is never chopped up. Returns [] when no split exists or
        the word already occurs as-is.
        """
        word = word.lower()
        if word in self.document_vocab or len(word) < 4 or max_parts < 2:
            return []
        # best[i] = (score, parts) for word[:i]
        best = {0: (0.0, [])}
        for end in range(2, len(word) + 1):
            for start in range(0, end - 1):
                if start not in best:
                    continue
                part = word[start:end]
                if part not in self.document_vocab:
                    continue
                score, parts = best[start]
                if len(parts) >= max_parts:
                    continue
                candidate = (score + math.log1p(self.document_vocab[part])
                             - (0.5 if parts else 0.0), parts + [part])
                if end not in best or candidate[0] > best[end][0]:
                    best[end] = candidate
        result = best.get(len(word), (0.0, []))[1]
        return result if len(result) >= 2 else []
    def suggest_query(self, query, limit=3):
        """Per-term suggestions plus a corrected query string.

        Terms that already occur in the documents are left alone.
        A missing term is replaced by its top suggestion when one
        exists, and kept as typed when nothing is close, so the
        correction never silently invents a different search.
        """
        terms = []
        corrected = []
        for word in tokenize(query):
            if word in self.document_vocab:
                terms.append({"query_term": word, "in_documents": True,
                              "suggestions": [], "segmentation": []})
                corrected.append(word)
                continue
            segmentation = self.segment_token(word)
            if segmentation:
                terms.append({"query_term": word, "in_documents": False,
                              "suggestions": [],
                              "segmentation": segmentation})
                corrected.extend(segmentation)
                continue
            suggestions = self.suggest_terms(word, limit=limit)
            terms.append({"query_term": word, "in_documents": False,
                          "suggestions": suggestions,
                          "segmentation": []})
            corrected.append(suggestions[0]["term"] if suggestions else word)
        corrected_query = " ".join(corrected)
        return {
            "query": query,
            "terms": terms,
            "corrected_query": corrected_query,
            "changed": corrected_query != " ".join(tokenize(query)),
        }
    def complete_prefix(self, prefix, limit=5):
        """Autocomplete a half-typed term from real document words.

        Ranked by how often the word occurs in the documents, then
        alphabetically, so the completion a user most likely wants
        comes first and equal cases stay deterministic.
        """
        if limit < 1:
            raise ValueError("limit>=1")
        prefix = prefix.lower()
        matches = [(word, count) for word, count
                   in self.document_vocab.items()
                   if word.startswith(prefix) and word != prefix]
        matches.sort(key=lambda item: (-item[1], item[0]))
        return [{"term": word, "document_frequency": count}
                for word, count in matches[:limit]]
    def related_terms(self, word, limit=5):
        """Document words that keep company with `word`.

        Co-occurrence over documents, scored by cosine-style overlap
        co / sqrt(freq(word) * freq(other)) so a word appearing in
        every document does not win just by being common. Useful for
        query expansion ideas and for seeing what a term means in
        this corpus; it does not change ranking by itself.
        """
        if limit < 1:
            raise ValueError("limit>=1")
        word = word.lower()
        containing = [set(toks) for toks in self.doc_tokens if word in toks]
        if not containing:
            return []
        co = Counter()
        for toks in containing:
            for other in toks:
                if other != word:
                    co[other] += 1
        related = [{
            "term": other,
            "cooccurrence": count,
            "document_frequency": self.document_vocab[other],
            "score": count / math.sqrt(len(containing)
                                       * self.document_vocab[other]),
        } for other, count in co.items()]
        related.sort(key=lambda item: (-item["score"],
                                       -item["cooccurrence"], item["term"]))
        return related[:limit]
    def popular_terms(self, limit=10, min_length=3):
        """Most frequent document words, for empty-query suggestions.

        Ranked by document frequency then alphabetically. Short glue
        words are filtered by min_length so the list reads like topics,
        not like `hai` / `me` / `wo` on repeat.
        """
        if limit < 1:
            raise ValueError("limit>=1")
        terms = [(word, count) for word, count in self.document_vocab.items()
                 if len(word) >= min_length]
        terms.sort(key=lambda item: (-item[1], item[0]))
        return [{"term": word, "document_frequency": count}
                for word, count in terms[:limit]]
    def lattice_for_query(self, query):
        """Variant lattice per query term, as searched.

        Returns {term: [(variant, probability), ...]} in query order,
        deduplicated. This is what the budget B actually bought for a
        query, inspectable before looking at any results.
        """
        lattice={}
        for word in tokenize(query):
            if word not in lattice:
                lattice[word]=self._query_terms(word)
        return lattice
    def search(self, query, k=10, min_coverage=0.0):
        if k<1: return []
        if min_coverage>0:
            return [r["doc_id"] for r in
                    self.search_explain(query,k,min_coverage)]
        return [doc_id for doc_id,_score,_matches in self._ranked(query)[:k]]
    def _highlight(self, doc_id, matches):
        """Document with matched tokens wrapped in **...**.

        A token counts as matched if it is the matched variant itself
        or (index lattice) expands to it, so doc token `nhi` highlights
        when the query matched its indexed form `nahi`.
        """
        wanted={m["matched_variant"] for m in matches}
        def mark(match):
            token=match.group(0); lowered=token.lower()
            forms={lowered}
            if self.mode=="variant":
                forms.update(v for v,_p in variant_lattice(
                    lowered,self.budget,self.learned,self.source))
            return f"**{token}**" if forms & wanted else token
        return re.sub(r"[A-Za-z0-9]+",mark,self.docs[doc_id])
    def _highlight_positions(self, doc_id, positions):
        """Document with the tokens at `positions` wrapped in **...**.

        Positions count tokens, not characters, so punctuation and
        spacing in the original document survive untouched. This is
        what phrase search highlights: the exact words that formed
        the phrase, not every occurrence of those words.
        """
        wanted=set(positions); seen=[-1]
        def mark(match):
            seen[0]+=1
            token=match.group(0)
            return f"**{token}**" if seen[0] in wanted else token
        return re.sub(r"[A-Za-z0-9]+",mark,self.docs[doc_id])
    def search_explain(self, query, k=10, min_coverage=0.0, offset=0):
        """Ranked results with the reason each document matched.

        Each result is JSON-serialisable: doc_id, document, total score
        and one match entry per query term that hit, naming the exact
        spelling variant responsible. Query terms with no match in a
        document are simply absent from its matches, so partial matches
        and short-token collisions are visible at a glance.
        """
        if k<1: return []
        if not 0.0<=min_coverage<=1.0:
            raise ValueError("min_coverage must be between 0 and 1")
        query_terms=list(dict.fromkeys(tokenize(query)))
        results=[]
        for doc_id,score,matches in self._ranked(query):
            matched_terms={m["query_term"] for m in matches}
            coverage=(len(matched_terms)/len(query_terms)
                      if query_terms else 0.0)
            if coverage<min_coverage: continue
            results.append({
                "rank": len(results)+1,
                "doc_id": doc_id,
                "document": self.docs[doc_id],
                "highlighted_document": self._highlight(doc_id,matches),
                "score": score,
                "coverage": coverage,
                "unmatched_terms": [t for t in query_terms
                                    if t not in matched_terms],
                "matches": matches,
            })
            if len(results)>=offset+k: break
        page=results[offset:offset+k] if offset>=0 else []
        for rank,result in enumerate(page,start=offset+1):
            result["rank"]=rank
        return page

    # -- phrase search ------------------------------------------------
    # Bag-of-words BM25 cannot tell "school jana hai" from "jana
    # school hai". Phrase search keeps word order: every phrase term
    # must match a document token in order, spelling variants still
    # allowed, with at most max_gap extra words between neighbours.
    # It is an opt-in layer; plain search ranking is untouched.
    # Candidates come from the positional index (exact token ->
    # positions), with variant matching resolved once per distinct
    # document word, so a phrase query checks candidate documents
    # only instead of scanning every document's tokens.
    def _token_match_probability(self, query_term, doc_token):
        """How well one document token can stand for one query term.

        Exact spelling is 1. In variant modes the two lattices must
        share a form, and the probability is the best product
        p(shared|query) * p(shared|document), so `gana` matches the
        document token `gaana` at 0.90 and `nahi` matches `nhi` at
        0.95. Plain mode is exact only; normalize mode compares the
        normalized forms the index already stores.
        """
        if self.mode == "normalize":
            return 1.0 if (normalize_token(query_term, self.learned_map)
                           == doc_token) else 0.0
        if query_term == doc_token:
            return 1.0
        if self.mode == "plain":
            return 0.0
        query_forms = dict(variant_lattice(
            query_term, self.budget, self.learned, self.source))
        best = 0.0
        for form, doc_p in variant_lattice(
                doc_token, self.budget, self.learned, self.source):
            if form in query_forms:
                best = max(best, query_forms[form] * doc_p)
        return best

    def _phrase_candidates(self, phrase_terms, min_probability):
        """Candidate hits per phrase term, from the positional index.

        For each term, distinct document words are tested once for a
        variant match (vocabulary, not corpus), and matching words
        contribute their stored positions. Returns (per_term,
        vocabulary_checked) where per_term[i] maps doc_id to sorted
        [(position, probability), ...]. A document can only contain
        the phrase if it appears in every term's map, so callers
        intersect the maps and run the occurrence DP only there.
        Results are identical to scanning every document: the same
        _token_match_probability decides, just once per distinct
        word instead of once per occurrence.
        """
        per_term = []
        vocabulary_checked = 0
        for term in phrase_terms:
            hits_by_doc = {}
            for word in self.document_vocab:
                vocabulary_checked += 1
                probability = self._token_match_probability(term, word)
                if probability < min_probability or probability <= 0:
                    continue
                for doc_id, positions in self.positions.get(
                        word, {}).items():
                    hits_by_doc.setdefault(doc_id, []).extend(
                        (position, probability)
                        for position in positions)
            for hits in hits_by_doc.values():
                hits.sort()
            per_term.append(hits_by_doc)
        return per_term, vocabulary_checked

    def _phrase_matches(self, phrase_terms, max_gap, min_probability):
        """{doc_id: occurrence} for a phrase, candidates only.

        Records phrase_scan_stats so the saving over the old
        scan-every-document path is measurable, not just claimed.
        """
        per_term, vocabulary_checked = self._phrase_candidates(
            phrase_terms, min_probability)
        candidate_docs = (set.intersection(
            *(set(hits) for hits in per_term)) if per_term else set())
        matches = {}
        for doc_id in sorted(candidate_docs):
            occurrence = self._phrase_occurrence(
                doc_id, phrase_terms, max_gap, min_probability,
                per_term=[hits[doc_id] for hits in per_term])
            if occurrence is not None:
                matches[doc_id] = occurrence
        self._last_phrase_scan = {
            "phrase": " ".join(phrase_terms),
            "documents_total": self.N,
            "documents_checked": len(candidate_docs),
            "candidate_positions": sum(
                len(hits) for term_hits in per_term
                for hits in term_hits.values()),
            "vocabulary_checked": vocabulary_checked,
            "documents_matched": len(matches),
        }
        return matches

    def _phrase_occurrence(self, doc_id, phrase_terms, max_gap,
                           min_probability, per_term=None):
        """Best in-order occurrence of a phrase in one document, or None.

        Dynamic programming over token positions: a state is the best
        partial match ending at a position, scored by log probability
        then shortest span. That keeps repeated words ("hai hai hai")
        from exploding into every combination, and the returned
        occurrence is the most probable, tightest, earliest one.
        per_term optionally supplies precomputed candidate hits for
        this document (from _phrase_candidates); without it the
        document's tokens are scanned directly.
        """
        doc_tokens = self.doc_tokens[doc_id]
        original_tokens = tokenize(self.docs[doc_id])
        if per_term is None:
            per_term = []
            for term in phrase_terms:
                hits = []
                for position, doc_token in enumerate(doc_tokens):
                    probability = self._token_match_probability(
                        term, doc_token)
                    if probability >= min_probability and probability > 0:
                        hits.append((position, probability))
                if not hits:
                    return None
                per_term.append(hits)
        elif any(not hits for hits in per_term):
            return None
        # states: end position -> (log_prob, start, matches tuple)
        states = {}
        for position, probability in per_term[0]:
            states[position] = (math.log(probability), position,
                                ((position, probability),))
        for term_index in range(1, len(phrase_terms)):
            next_states = {}
            for position, probability in per_term[term_index]:
                best = None
                for prev_position, (log_p, start, matches) in states.items():
                    gap = position - prev_position - 1
                    if gap < 0 or gap > max_gap:
                        continue
                    candidate = (log_p + math.log(probability), start,
                                 matches + ((position, probability),))
                    if (best is None
                            or (candidate[0], -(position - candidate[1]),
                                -candidate[1])
                            > (best[0], -(position - best[1]), -best[1])):
                        best = candidate
                if best is not None:
                    next_states[position] = best
            states = next_states
            if not states:
                return None
        log_p, start, matches = max(
            states.values(),
            key=lambda state: (state[0], -(state[2][-1][0] - state[1]),
                               -state[1]))
        end = matches[-1][0]
        return {
            "phrase": " ".join(phrase_terms),
            "probability": math.exp(log_p),
            "start": start,
            "end": end,
            "span_length": end - start + 1,
            "gap_words": (end - start + 1) - len(phrase_terms),
            "matches": [{
                "query_term": term,
                "document_token": (original_tokens[position]
                                   if position < len(original_tokens)
                                   else doc_tokens[position]),
                "position": position,
                "probability": probability,
            } for term, (position, probability)
                in zip(phrase_terms, matches)],
        }

    @staticmethod
    def _check_phrase_args(max_gap, min_probability):
        if not isinstance(max_gap, int) or max_gap < 0:
            raise ValueError("max_gap must be an integer >= 0")
        if not 0.0 < min_probability <= 1.0:
            raise ValueError("min_probability must be in (0, 1]")

    def search_phrase(self, phrase, k=10, max_gap=0,
                      min_probability=0.3, offset=0):
        """Documents containing the phrase in order, variants allowed.

        ``search_phrase("gana acha")`` finds "gaana accha hai" but not
        "accha gaana hai": order matters, spelling may vary. Ranking
        stays the evaluated BM25 score for the phrase terms, with the
        phrase probability breaking ties, and each result shows the
        exact span that matched. max_gap allows that many extra words
        between neighbouring phrase terms (0 = adjacent).
        """
        self._check_phrase_args(max_gap, min_probability)
        terms = tokenize(phrase)
        if not terms:
            raise ValueError("phrase must contain at least one word")
        if k < 1:
            return []
        scores = {doc_id: score
                  for doc_id, score, _matches in self._ranked(phrase)}
        results = []
        for doc_id, occurrence in self._phrase_matches(
                terms, max_gap, min_probability).items():
            results.append({
                "doc_id": doc_id,
                "document": self.docs[doc_id],
                "highlighted_document": self._highlight_positions(
                    doc_id, [m["position"]
                             for m in occurrence["matches"]]),
                "score": scores.get(doc_id, 0.0),
                "coverage": 1.0,
                "unmatched_terms": [],
                "phrase": occurrence["phrase"],
                "phrase_probability": occurrence["probability"],
                "span": {key: occurrence[key]
                         for key in ("start", "end", "span_length",
                                     "gap_words")},
                "matches": occurrence["matches"],
            })
        results.sort(key=lambda r: (-r["score"],
                                    -r["phrase_probability"], r["doc_id"]))
        page = results[offset:offset + k] if offset >= 0 else []
        for rank, result in enumerate(page, start=offset + 1):
            result["rank"] = rank
        return page

    def _doc_matches_term(self, doc_id, term, min_probability=0.3):
        """True if any document token can stand for term (variants ok)."""
        return any(self._token_match_probability(term, token)
                   >= min_probability
                   for token in set(self.doc_tokens[doc_id]))

    def search_query(self, query, k=10, max_gap=0,
                     min_probability=0.3, offset=0, min_words=0,
                     max_words=None):
        """Search-box query: quoted phrases must occur, free terms rank.

        ``search_query('"school jana" kal')`` only returns documents
        where "school jana" occurs in order (variants allowed), ranked
        by BM25 over every term, so `kal` lifts documents that also
        mention it without being required. `+term` must match and
        `-term` must not (spelling variants count both ways), and
        `term*` expands to document words with that prefix. With no
        quotes or operators this is exactly search_explain.
        """
        self._check_phrase_args(max_gap, min_probability)
        parsed = parse_query(query)
        if not (parsed["phrases"] or parsed["required_terms"]
                or parsed["excluded_terms"] or parsed["wildcard_terms"]
                or parsed["fuzzy_terms"] or parsed["or_groups"]
                or parsed["boosts"] or parsed["field_terms"]
                or min_words or max_words is not None):
            return self.search_explain(query, k)
        if k < 1:
            return []
        expanded = [item["term"] for prefix in parsed["wildcard_terms"]
                    for item in self.complete_prefix(prefix, limit=20)]
        expanded += [item["term"] for term in parsed["fuzzy_terms"]
                     for item in self.suggest_terms(term, limit=5)]
        expanded += [term for group in parsed["or_groups"]
                     for term in group]
        all_terms = (parsed["terms"] + parsed["required_terms"] + expanded
                     + [t for values in parsed["field_terms"].values()
                        for t in values]
                     + [term for phrase in parsed["phrases"]
                        for term in phrase])
        # A positive term that expands to nothing (zzzz*, ~zzzz) is a
        # search for something absent, not a browse-everything query.
        # Only exclusion/length-only queries list the whole corpus.
        has_positive = bool(parsed["terms"] or parsed["required_terms"]
                            or parsed["phrases"]
                            or parsed["wildcard_terms"]
                            or parsed["fuzzy_terms"]
                            or parsed["or_groups"])
        if has_positive and not all_terms:
            return []
        explained = {r["doc_id"]: r for r in
                     self.search_explain(" ".join(all_terms), self.N)}
        per_phrase = [self._phrase_matches(phrase_terms, max_gap,
                                           min_probability)
                      for phrase_terms in parsed["phrases"]]
        if per_phrase:
            candidate_docs = set.intersection(
                *(set(matches) for matches in per_phrase))
        elif all_terms:
            candidate_docs = set(explained)
        else:
            candidate_docs = set(range(self.N))
        candidate_docs = {
            doc_id for doc_id in candidate_docs
            if all(self._doc_matches_term(doc_id, term, min_probability)
                   for term in parsed["required_terms"])
            and not any(self._doc_matches_term(doc_id, term,
                                               min_probability)
                        for term in parsed["excluded_terms"])
            and min_words <= len(self.doc_tokens[doc_id])
            and (max_words is None
                 or len(self.doc_tokens[doc_id]) <= max_words)
            and all(any(self._doc_matches_term(doc_id, term,
                                               min_probability)
                        for term in group)
                    for group in parsed["or_groups"])}
        results = []
        for doc_id in sorted(candidate_docs):
            occurrences = [matches[doc_id] for matches in per_phrase]
            base = explained.get(doc_id, {
                "doc_id": doc_id, "document": self.docs[doc_id],
                "score": 0.0, "coverage": 0.0,
                "unmatched_terms": list(dict.fromkeys(all_terms)),
                "matches": []})
            positions = [m["position"] for occurrence in occurrences
                         for m in occurrence["matches"]]
            base = dict(base)
            if positions:
                base["highlighted_document"] = self._highlight_positions(
                    doc_id, positions)
            base["phrases"] = occurrences
            base["required_terms"] = parsed["required_terms"]
            base["excluded_terms"] = parsed["excluded_terms"]
            base["wildcard_expansions"] = expanded
            for term, weight in parsed["boosts"].items():
                if self._doc_matches_term(doc_id, term, min_probability):
                    base["score"] *= weight
            base["boosts"] = parsed["boosts"]
            base["field_terms"] = parsed["field_terms"]
            results.append(base)
        results.sort(key=lambda r: (-r["score"], r["doc_id"]))
        page = results[offset:offset + k] if offset >= 0 else []
        for rank, result in enumerate(page, start=offset + 1):
            result["rank"] = rank
        return page


    def search_near(self, first, second, distance=3, k=10,
                    min_probability=0.3):
        """Two terms within `distance` words, either order, variants ok.

        Phrase search cares about order; proximity search only cares
        that the words are close, like NEAR in a real search engine.
        Each result shows the closest pair and its word distance.
        """
        if distance < 1:
            raise ValueError("distance>=1")
        first_terms, second_terms = tokenize(first), tokenize(second)
        if len(first_terms) != 1 or len(second_terms) != 1:
            raise ValueError("search_near takes one word each side")
        per_term, _checked = self._phrase_candidates(
            [first_terms[0], second_terms[0]], min_probability)
        results = []
        for doc_id in sorted(set(per_term[0]) & set(per_term[1])):
            best = None
            for i, p1 in per_term[0][doc_id]:
                for j, p2 in per_term[1][doc_id]:
                    if i == j or abs(i - j) > distance:
                        continue
                    pair = (abs(i - j), -p1 * p2, i, j, p1, p2)
                    if best is None or pair < best:
                        best = pair
            if best is not None:
                gap, _neg, i, j, p1, p2 = best
                results.append({
                    "doc_id": doc_id, "document": self.docs[doc_id],
                    "highlighted_document": self._highlight_positions(
                        doc_id, [i, j]),
                    "distance": gap, "positions": [i, j],
                    "probability": p1 * p2,
                })
        results.sort(key=lambda r: (r["distance"],
                                    -r["probability"], r["doc_id"]))
        for rank, result in enumerate(results[:k], start=1):
            result["rank"] = rank
        return results[:k]

    def search_window(self, terms, window=5, k=10,
                      min_probability=0.3):
        """All terms inside one window of `window` words, any order.

        A looser phrase: every term must appear (variants allowed)
        within a single span, but neighbours need not be adjacent
        and order is free. Returns the tightest span per document.
        """
        query_terms = tokenize(terms) if isinstance(terms, str) else list(terms)
        if not query_terms:
            raise ValueError("terms must not be empty")
        if window < len(query_terms):
            raise ValueError("window must fit every term")
        results = []
        for doc_id, tokens in enumerate(self.doc_tokens):
            hits = []
            for term in query_terms:
                positions = [i for i, token in enumerate(tokens)
                             if self._token_match_probability(term, token)
                             >= min_probability]
                if not positions:
                    break
                hits.append(positions)
            else:
                best = None
                for start in hits[0]:
                    chosen = [start]
                    for positions in hits[1:]:
                        chosen.append(min(
                            positions, key=lambda p: abs(p - start)))
                    span = max(chosen) - min(chosen) + 1
                    if span <= window and (best is None or span < best[0]):
                        best = (span, sorted(chosen))
                if best is not None:
                    span, chosen = best
                    results.append({
                        "doc_id": doc_id,
                        "document": self.docs[doc_id],
                        "highlighted_document":
                            self._highlight_positions(doc_id, chosen),
                        "span_length": span, "positions": chosen,
                    })
        results.sort(key=lambda r: (r["span_length"], r["doc_id"]))
        for rank, result in enumerate(results[:k], start=1):
            result["rank"] = rank
        return results[:k]

    def term_stats(self, term):
        """Document frequency, IDF and lattice for one term."""
        tokens = tokenize(term)
        if len(tokens) != 1:
            raise ValueError("term_stats takes one word")
        word = tokens[0]
        return {
            "term": word,
            "document_frequency": self.document_vocab.get(word, 0),
            "documents_containing": sum(
                1 for toks in self.doc_tokens if word in toks),
            "idf": self._idf(word),
            "lattice": [[v, p] for v, p in variant_lattice(
                word, self.budget, self.learned, self.source)],
        }

    def expand_query(self, query, limit=3):
        """Related terms that could widen a query, per query term."""
        expansion = {}
        for term in tokenize(query):
            related = self.related_terms(term, limit=limit)
            if not related:
                for variant, _p in variant_lattice(
                        term, self.budget, self.learned, self.source)[1:]:
                    related = self.related_terms(variant, limit=limit)
                    if related:
                        break
            if related:
                expansion[term] = related
        return expansion

    def cooccurrence(self, limit=20):
        """Strongest word pairs sharing a document, for exploration."""
        counts = Counter()
        for tokens in self.doc_tokens:
            unique = sorted(set(tokens))
            for i, first in enumerate(unique):
                for second in unique[i + 1:]:
                    counts[(first, second)] += 1
        ranked = sorted(counts.items(),
                        key=lambda item: (-item[1], item[0]))
        return [{"terms": list(pair), "documents": count}
                for pair, count in ranked[:limit]]

    def explain_query(self, query):
        """How a query will be read, before running it."""
        parsed = parse_query(query)
        return {
            "query": query,
            "parsed": parsed,
            "lattices": {term: [[v, p] for v, p in variant_lattice(
                term, self.budget, self.learned, self.source)]
                for term in parsed["terms"] + parsed["required_terms"]},
            "stopwords_ignored": [t for t in tokenize(query)
                                  if t in self.stopwords],
        }

    def compare_modes(self, query, k=5):
        """Same query under plain/variant/normalize, side by side."""
        out = {}
        for mode in ("plain", "variant", "normalize"):
            index = BM25Index(self.docs, mode, self.budget, self.gamma,
                              self.learned, self.source, self.learned_map)
            out[mode] = [{"doc_id": r["doc_id"], "score": r["score"]}
                         for r in index.search_explain(query, k)]
        return out

    def make_snippet(self, doc_id, positions=None, window=6):
        """Short excerpt around matched positions, matches highlighted.

        Long documents should not flood a results page: the snippet
        keeps `window` words either side of the first match and marks
        truncation with an ellipsis. Positions count tokens, as in
        phrase search.
        """
        if window < 0:
            raise ValueError("window>=0")
        tokens = list(re.finditer(r"[A-Za-z0-9]+", self.docs[doc_id]))
        if not tokens:
            return self.docs[doc_id]
        wanted = set(positions or [])
        centre = min(wanted) if wanted else 0
        start = max(0, centre - window)
        end = min(len(tokens), centre + window + 1)
        parts = []
        for index in range(start, end):
            token = tokens[index].group(0)
            parts.append(f"**{token}**" if index in wanted else token)
        snippet = " ".join(parts)
        if start:
            snippet = "... " + snippet
        if end < len(tokens):
            snippet += " ..."
        return snippet

    def facets(self, results, limit=10):
        """Frequent document words across a result set, for filtering.

        Counts documents, not occurrences, so one long document
        cannot dominate. Feed it search_explain/search_query results;
        it reads their doc_ids only.
        """
        if limit < 1:
            raise ValueError("limit>=1")
        counts = Counter()
        for result in results:
            counts.update(set(self.doc_tokens[result["doc_id"]]))
        ranked = sorted(counts.items(), key=lambda item: (-item[1], item[0]))
        return [{"term": term, "documents": count}
                for term, count in ranked[:limit]]

    def search_with_suggestions(self, query, k=10):
        """Search, and rescue a weak query with its corrected form.

        Returns the original explained results, the suggestion info,
        and corrected results only when the correction changed the
        query and the original search was empty or partial. A query
        that already matches fully is never second-guessed.
        """
        results = self.search_explain(query, k)
        info = self.suggest_query(query)
        weak = not results or max(r["coverage"] for r in results) < 1.0
        corrected_results = []
        if info["changed"] and weak:
            corrected_results = self.search_explain(info["corrected_query"], k)
        return {
            "query": query,
            "results": results,
            "suggestions": info,
            "corrected_query": info["corrected_query"],
            "corrected_results": corrected_results,
            "rescued": bool(corrected_results) and not results,
        }

class QueryVariantIndex(BM25Index):
    """Plain index, lattice only at query time: blow-up = 1 by construction."""
    def __init__(self, docs, budget=4, gamma=1.0, learned=None, source="both"):
        super().__init__(docs, "plain", budget, gamma, learned, source); self.mode="variant"
