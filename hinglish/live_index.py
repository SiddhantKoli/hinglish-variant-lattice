"""A living Hinglish index: add, remove, update, save, load.

The base BM25Index is built once from a fixed list of documents, so
its document ids are just positions in that list. That is fine for
evaluation, but a real search box needs documents to arrive and
leave while ids stay stable, and it needs the whole thing to
survive a restart.

LiveIndex wraps BM25Index with stable ids:

- add_document / remove_document / update_document, ids never reused
- search / search_explain returning the stable id, not the position
- save(path) / LiveIndex.load(path) as plain JSON
- a query log, so zero-result queries (the ones worth fixing next)
  are visible instead of silently lost

Honest limit: every mutation rebuilds the underlying BM25Index from
the current documents. That keeps ranking exactly identical to the
evaluated code path, at the cost of an O(corpus) rebuild per change.
Fine for demos and small corpora; a segmented index is future work.
Ranking and paper numbers are untouched: this is a wrapper.
"""
import copy
import csv
import gzip
import hashlib
import io
import os
import json
from collections import Counter
from contextlib import contextmanager

from hinglish_search import BM25Index, QueryVariantIndex, tokenize

SAVE_VERSION = 1
MODES = ("plain", "variant", "normalize", "query")


def _payload_checksum(payload):
    """SHA-256 of the save payload, so a tampered file is caught."""
    canonical = json.dumps(payload, ensure_ascii=False, sort_keys=True,
                           separators=(",", ":"))
    return hashlib.sha256(canonical.encode("utf-8")).hexdigest()


def _check_text(text):
    if not isinstance(text, str) or not text.strip():
        raise ValueError("document text must be a non-empty string")
    return text


class LiveIndex:
    """BM25Index with stable ids, mutation, persistence, query log."""

    def __init__(self, docs=None, mode="variant", budget=4, gamma=1.0,
                 learned=None, source="both", learned_map=None):
        if mode not in MODES:
            raise ValueError(f"unknown mode: {mode!r}")
        self.mode = mode
        self.budget = budget
        self.gamma = gamma
        self.learned = learned
        self.source = source
        self.learned_map = learned_map
        self._docs = {}          # stable id -> text, insertion ordered
        self._metadata = {}      # stable id -> {field: value}
        self._next_id = 0
        self._query_log = []     # {"query", "results", "zero_result"}
        self._snapshots = {}     # name -> captured document state
        self._saved_searches = {}  # name -> query
        self._undo_stack = []    # captured states, oldest first
        self._redo_stack = []
        self._change_log = []    # {"seq", "op", "doc_ids", "detail"}
        self._transaction_depth = 0
        self._undo_limit = 50
        for doc in docs or []:
            self._docs[self._next_id] = _check_text(doc)
            self._next_id += 1
        self._rebuild()

    # -- internals ---------------------------------------------------
    def _rebuild(self):
        self._ids = list(self._docs)            # position -> stable id
        texts = [self._docs[i] for i in self._ids]
        if self.mode == "query":
            self._index = QueryVariantIndex(
                texts, budget=self.budget, gamma=self.gamma,
                learned=self.learned, source=self.source)
        else:
            self._index = BM25Index(
                texts, mode=self.mode, budget=self.budget,
                gamma=self.gamma, learned=self.learned,
                source=self.source, learned_map=self.learned_map)

    def _stable(self, position):
        return self._ids[position]

    # -- captured state: snapshots, undo, transactions -------------
    def _capture_state(self):
        """Document state only; the query log is history, not state."""
        return {
            "documents": [{"id": i, "text": t,
                           "metadata": copy.deepcopy(
                               self._metadata.get(i, {}))}
                          for i, t in self._docs.items()],
            "next_id": self._next_id,
        }

    def _restore_state(self, state):
        self._docs = {}
        self._metadata = {}
        for entry in state["documents"]:
            doc_id = entry["id"]
            self._docs[doc_id] = _check_text(entry["text"])
            if entry.get("metadata"):
                self._metadata[doc_id] = copy.deepcopy(entry["metadata"])
        self._next_id = state["next_id"]
        self._rebuild()

    def _record_change(self, op, doc_ids, detail=""):
        self._change_log.append({
            "seq": len(self._change_log) + 1,
            "op": op,
            "doc_ids": list(doc_ids),
            "detail": detail,
        })

    def _before_mutation(self):
        """Push an undo point, unless a transaction owns the batch."""
        if self._transaction_depth == 0:
            self._undo_stack.append(self._capture_state())
            del self._undo_stack[:-self._undo_limit]
            self._redo_stack = []

    def change_log(self):
        """Every document change, oldest first (copies)."""
        return copy.deepcopy(self._change_log)

    def clear_change_log(self):
        self._change_log = []

    def snapshot(self, name):
        """Save a named restore point. Returns its summary.

        Taking a snapshot with an existing name replaces that point;
        the summary says so instead of failing silently.
        """
        if not isinstance(name, str) or not name.strip():
            raise ValueError("snapshot name must be a non-empty string")
        replaced = name in self._snapshots
        self._snapshots[name] = self._capture_state()
        self._record_change("snapshot", list(self._docs), name)
        return {"name": name, "documents": len(self._docs),
                "next_id": self._next_id, "replaced": replaced}

    def list_snapshots(self):
        """Snapshot summaries in the order they were taken."""
        return [{"name": name,
                 "documents": len(state["documents"]),
                 "next_id": state["next_id"]}
                for name, state in self._snapshots.items()]

    def restore_snapshot(self, name):
        """Roll documents back to a named snapshot (itself undoable)."""
        if name not in self._snapshots:
            raise KeyError(f"no snapshot named {name!r}")
        self._before_mutation()
        self._restore_state(copy.deepcopy(self._snapshots[name]))
        self._record_change("restore_snapshot", list(self._docs), name)
        return {"name": name, "documents": len(self._docs)}

    def delete_snapshot(self, name):
        if name not in self._snapshots:
            raise KeyError(f"no snapshot named {name!r}")
        del self._snapshots[name]
        self._record_change("delete_snapshot", [], name)
        return name

    def export_snapshot(self, name):
        """A snapshot as plain JSON-ready data, for moving it around."""
        if name not in self._snapshots:
            raise KeyError(f"no snapshot named {name!r}")
        return {"version": SAVE_VERSION, "name": name,
                "state": copy.deepcopy(self._snapshots[name])}

    def import_snapshot(self, payload, name=None):
        """Store an exported snapshot under name (default: its own)."""
        if payload.get("version") != SAVE_VERSION:
            raise ValueError(
                f"unsupported snapshot version: {payload.get('version')!r}")
        state = payload["state"]
        # Validate before storing, so a bad import changes nothing.
        seen = set()
        for entry in state["documents"]:
            if entry["id"] in seen:
                raise ValueError(
                    f"duplicate document id in snapshot: {entry['id']}")
            seen.add(entry["id"])
            _check_text(entry["text"])
        name = name or payload.get("name")
        if not isinstance(name, str) or not name.strip():
            raise ValueError("snapshot name must be a non-empty string")
        replaced = name in self._snapshots
        self._snapshots[name] = copy.deepcopy(state)
        self._record_change("import_snapshot", sorted(seen), name)
        return {"name": name, "documents": len(seen),
                "replaced": replaced}

    @property
    def can_undo(self):
        return bool(self._undo_stack)

    @property
    def can_redo(self):
        return bool(self._redo_stack)

    def undo(self):
        """Step one document change back. False when nothing to undo."""
        if not self._undo_stack:
            return False
        self._redo_stack.append(self._capture_state())
        self._restore_state(self._undo_stack.pop())
        self._record_change("undo", list(self._docs))
        return True

    def redo(self):
        """Re-apply an undone change. False when nothing to redo."""
        if not self._redo_stack:
            return False
        self._undo_stack.append(self._capture_state())
        self._restore_state(self._redo_stack.pop())
        self._record_change("redo", list(self._docs))
        return True

    def clear_history(self):
        """Drop undo/redo points (snapshots and documents stay)."""
        cleared = len(self._undo_stack) + len(self._redo_stack)
        self._undo_stack = []
        self._redo_stack = []
        return cleared

    @contextmanager
    def transaction(self):
        """All-or-nothing batch: any error rolls every change back.

            with index.transaction():
                index.add_document(...)
                index.remove_document(bad_id)   # raises -> no adds kept

        A successful transaction is one undo step, however many
        changes it made. Nested transactions join the outer one.
        """
        if self._transaction_depth > 0:
            self._transaction_depth += 1
            try:
                yield self
            finally:
                self._transaction_depth -= 1
            return
        before = self._capture_state()
        changes_before = len(self._change_log)
        self._transaction_depth = 1
        try:
            yield self
        except BaseException:
            self._transaction_depth = 0
            self._restore_state(before)
            del self._change_log[changes_before:]
            self._record_change("transaction_rollback", list(self._docs))
            raise
        self._transaction_depth = 0
        self._undo_stack.append(before)
        del self._undo_stack[:-self._undo_limit]
        self._redo_stack = []
        self._record_change("transaction_commit", list(self._docs))

    def apply_operations(self, operations):
        """Run add/update/remove/set_metadata dicts atomically.

        Each operation is {"op": "add", "text": ..., "metadata": {...}},
        {"op": "update", "id": ..., "text": ...},
        {"op": "remove", "id": ...} or
        {"op": "set_metadata", "id": ..., "metadata": {...}}.
        Returns one result per operation (new id, removed text, ...).
        One bad operation rolls the whole batch back.
        """
        results = []
        with self.transaction():
            for operation in operations:
                kind = operation.get("op")
                if kind == "add":
                    results.append(self.add_document(
                        operation["text"], operation.get("metadata")))
                elif kind == "update":
                    results.append(self.update_document(
                        operation["id"], operation["text"]))
                elif kind == "remove":
                    results.append(self.remove_document(operation["id"]))
                elif kind == "set_metadata":
                    results.append(self.set_metadata(
                        operation["id"], operation["metadata"]))
                else:
                    raise ValueError(f"unknown operation: {kind!r}")
        return results

    def verify_integrity(self):
        """Check the invariants search relies on; report, never fix."""
        issues = []
        for doc_id, text in self._docs.items():
            if not isinstance(text, str) or not text.strip():
                issues.append(f"document {doc_id} has empty text")
            if not isinstance(self._metadata.get(doc_id, {}), dict):
                issues.append(f"document {doc_id} metadata is not a dict")
        for doc_id in self._metadata:
            if doc_id not in self._docs:
                issues.append(f"orphan metadata for missing doc {doc_id}")
        if self._docs and self._next_id <= max(self._docs):
            issues.append(
                f"next_id {self._next_id} would reuse a live id")
        if self._next_id < 0:
            issues.append(f"next_id {self._next_id} is negative")
        if list(self._ids) != list(self._docs):
            issues.append("search positions do not match live documents")
        return {"ok": not issues, "issues": issues,
                "documents": len(self._docs),
                "snapshots": len(self._snapshots),
                "next_id": self._next_id}

    def repair(self):
        """Fix what can be fixed safely; return the actions taken.

        Orphan metadata is dropped and a too-small next_id is raised
        past every live id. Documents themselves are never invented
        or deleted here.
        """
        actions = []
        orphans = [i for i in self._metadata if i not in self._docs]
        for doc_id in orphans:
            del self._metadata[doc_id]
        if orphans:
            actions.append(f"dropped orphan metadata for {sorted(orphans)}")
        floor = (max(self._docs) + 1) if self._docs else 0
        if self._next_id < floor:
            actions.append(
                f"raised next_id {self._next_id} -> {floor}")
            self._next_id = floor
        self._rebuild()
        if actions:
            self._record_change("repair", list(self._docs),
                                "; ".join(actions))
        return {"actions": actions, "ok": self.verify_integrity()["ok"]}

    def clone(self):
        """An independent copy: same documents, ids, log, snapshots."""
        other = LiveIndex(mode=self.mode, budget=self.budget,
                          gamma=self.gamma, learned=self.learned,
                          source=self.source,
                          learned_map=self.learned_map)
        other._restore_state(self._capture_state())
        other._query_log = copy.deepcopy(self._query_log)
        other._snapshots = copy.deepcopy(self._snapshots)
        other._change_log = copy.deepcopy(self._change_log)
        return other

    # -- documents ---------------------------------------------------
    def __len__(self):
        return len(self._docs)

    def __contains__(self, doc_id):
        return doc_id in self._docs

    def documents(self):
        """[(stable_id, text), ...] in insertion order."""
        return list(self._docs.items())

    def get_document(self, doc_id):
        if doc_id not in self._docs:
            raise KeyError(f"no document with id {doc_id}")
        return self._docs[doc_id]

    def add_document(self, text, metadata=None):
        """Add one document; returns its new stable id."""
        text = _check_text(text)
        self._before_mutation()
        doc_id = self._next_id
        self._docs[doc_id] = text
        if metadata:
            self._metadata[doc_id] = dict(metadata)
        self._next_id += 1
        self._rebuild()
        self._record_change("add", [doc_id])
        return doc_id

    def add_documents(self, texts):
        """Add many documents with one rebuild; returns their ids.

        Every text is checked first, so one bad text adds nothing.
        """
        texts = [_check_text(text) for text in texts]
        if not texts:
            return []
        self._before_mutation()
        ids = []
        for text in texts:
            ids.append(self._next_id)
            self._docs[self._next_id] = text
            self._next_id += 1
        self._rebuild()
        self._record_change("add_many", ids)
        return ids

    def remove_document(self, doc_id):
        """Remove a document. Its id is never reused."""
        if doc_id not in self._docs:
            raise KeyError(f"no document with id {doc_id}")
        self._before_mutation()
        removed = self._docs.pop(doc_id)
        self._metadata.pop(doc_id, None)
        self._rebuild()
        self._record_change("remove", [doc_id])
        return removed

    def update_document(self, doc_id, text):
        """Replace a document's text, keeping its stable id."""
        if doc_id not in self._docs:
            raise KeyError(f"no document with id {doc_id}")
        text = _check_text(text)
        self._before_mutation()
        self._docs[doc_id] = text
        self._rebuild()
        self._record_change("update", [doc_id])
        return doc_id

    # -- search ------------------------------------------------------
    def set_metadata(self, doc_id, metadata):
        """Attach fields (author, tag, source...) to a document."""
        if doc_id not in self._docs:
            raise KeyError(f"no document with id {doc_id}")
        self._before_mutation()
        self._metadata[doc_id] = dict(metadata)
        self._record_change("set_metadata", [doc_id])
        return dict(self._metadata[doc_id])

    def get_metadata(self, doc_id):
        if doc_id not in self._docs:
            raise KeyError(f"no document with id {doc_id}")
        return dict(self._metadata.get(doc_id, {}))

    def filter_by_metadata(self, results, **fields):
        """Keep results whose metadata matches every field=value."""
        return [r for r in results
                if all(self._metadata.get(r["doc_id"], {}).get(k) == v
                       for k, v in fields.items())]

    def remove_documents(self, doc_ids):
        """Remove many documents with one rebuild; returns removed texts.

        All ids are checked before anything is removed, so a bad id
        cannot leave the index half-updated.
        """
        doc_ids = list(doc_ids)
        for doc_id in doc_ids:
            if doc_id not in self._docs:
                raise KeyError(f"no document with id {doc_id}")
        if not doc_ids:
            return []
        self._before_mutation()
        removed = [self._docs.pop(doc_id) for doc_id in doc_ids]
        for doc_id in doc_ids:
            self._metadata.pop(doc_id, None)
        self._rebuild()
        self._record_change("remove_many", doc_ids)
        return removed

    def find_duplicates(self, threshold=0.9):
        """Exact and near-duplicate document pairs, by token overlap.

        Similarity is Jaccard over token sets: 1.0 means the same
        words (order and punctuation ignored). Pairs at or above
        threshold are returned, most similar first, with stable ids.
        A corpus hygiene check, not a ranking change.
        """
        if not 0.0 < threshold <= 1.0:
            raise ValueError("threshold must be in (0, 1]")
        token_sets = {i: set(tokenize(text))
                      for i, text in self._docs.items()}
        pairs = []
        ids = sorted(token_sets)
        for left_index, left in enumerate(ids):
            for right in ids[left_index + 1:]:
                union = token_sets[left] | token_sets[right]
                if not union:
                    continue
                similarity = len(token_sets[left] & token_sets[right]) / len(union)
                if similarity >= threshold:
                    pairs.append({
                        "doc_ids": [left, right],
                        "similarity": similarity,
                        "exact": similarity == 1.0,
                    })
        pairs.sort(key=lambda pair: (-pair["similarity"], pair["doc_ids"]))
        return pairs

    def _log(self, query, result_count):
        self._query_log.append({
            "query": query,
            "results": result_count,
            "zero_result": result_count == 0,
        })

    def search(self, query, k=10, min_coverage=0.0):
        """Stable ids of the top-k matches, best first."""
        positions = self._index.search(query, k, min_coverage)
        ids = [self._stable(p) for p in positions]
        self._log(query, len(ids))
        return ids

    def search_explain(self, query, k=10, min_coverage=0.0, offset=0):
        """Explained results with doc_id remapped to the stable id."""
        results = self._index.search_explain(query, k, min_coverage,
                                             offset)
        for result in results:
            result["doc_id"] = self._stable(result["doc_id"])
        self._log(query, len(results))
        return results

    def search_phrase(self, phrase, k=10, max_gap=0,
                      min_probability=0.3):
        """Phrase results (word order matters) with stable ids.

        Logged like any other search, with the phrase in quotes, so a
        phrase that finds nothing shows up in the zero-result list
        instead of vanishing.
        """
        results = self._index.search_phrase(
            phrase, k, max_gap, min_probability)
        for result in results:
            result["doc_id"] = self._stable(result["doc_id"])
        self._log(f'"{phrase}"', len(results))
        return results

    def search_query(self, query, k=10, max_gap=0,
                     min_probability=0.3, offset=0, min_words=0,
                     max_words=None):
        """Quoted-phrase plus free-term search, with stable ids."""
        fetch = self._index.N if ":" in query else k
        results = self._index.search_query(
            query, fetch, max_gap, min_probability, offset=offset,
            min_words=min_words, max_words=max_words)
        for result in results:
            result["doc_id"] = self._stable(result["doc_id"])
        field_terms = results[0].get("field_terms", {}) if results else {}
        if field_terms:
            def matches(result):
                metadata = self._metadata.get(result["doc_id"], {})
                for field, values in field_terms.items():
                    held = metadata.get(field)
                    held = held if isinstance(held, list) else [held]
                    if not any(str(v).lower() in
                               [str(h).lower() for h in held]
                               for v in values):
                        return False
                return True
            results = [r for r in results if matches(r)][:k]
            for rank, result in enumerate(results, start=1):
                result["rank"] = rank
        self._log(query, len(results))
        return results

    def search_near(self, first, second, distance=3, k=10):
        """Proximity search with stable ids."""
        results = self._index.search_near(first, second, distance, k)
        for result in results:
            result["doc_id"] = self._stable(result["doc_id"])
        self._log(f"{first} NEAR/{distance} {second}", len(results))
        return results

    def search_window(self, terms, window=5, k=10):
        """Window search with stable ids."""
        results = self._index.search_window(terms, window, k)
        for result in results:
            result["doc_id"] = self._stable(result["doc_id"])
        self._log(f"WINDOW/{window} {terms}", len(results))
        return results

    def phrase_scan_stats(self):
        """What the last phrase search touched (positional index)."""
        return self._index.phrase_scan_stats()

    def search_with_suggestions(self, query, k=10):
        """Did-you-mean rescue, with stable ids throughout."""
        out = self._index.search_with_suggestions(query, k)
        for key in ("results", "corrected_results"):
            for result in out[key]:
                result["doc_id"] = self._stable(result["doc_id"])
        self._log(query, len(out["results"]) or len(out["corrected_results"]))
        return out

    # -- query log ---------------------------------------------------
    def query_log(self):
        return [dict(entry) for entry in self._query_log]

    def clear_query_log(self):
        self._query_log = []

    def query_stats(self):
        """Totals plus the zero-result queries worth fixing next."""
        total = len(self._query_log)
        zero = [e["query"] for e in self._query_log if e["zero_result"]]
        counts = Counter(e["query"] for e in self._query_log)
        return {
            "queries": total,
            "zero_result_queries": len(zero),
            "zero_result_rate": (len(zero) / total) if total else 0.0,
            "zero_result_list": sorted(set(zero)),
            "top_queries": counts.most_common(5),
        }

    def make_snippet(self, doc_id, positions=None, window=6):
        """Snippet for a stable id (see BM25Index.make_snippet)."""
        if doc_id not in self._docs:
            raise KeyError(f"no document with id {doc_id}")
        return self._index.make_snippet(
            self._ids.index(doc_id), positions, window)

    def facets(self, results, limit=10):
        """Result-set facets; results carry stable ids here."""
        positions = [{"doc_id": self._ids.index(r["doc_id"])}
                     for r in results if r["doc_id"] in self._docs]
        return self._index.facets(positions, limit)

    def export_query_log_csv(self):
        """Query log as CSV text, zero-result rows included."""
        buffer = io.StringIO()
        writer = csv.writer(buffer)
        writer.writerow(["query", "results", "zero_result"])
        for entry in self._query_log:
            writer.writerow([entry["query"], entry["results"],
                             str(entry["zero_result"]).lower()])
        return buffer.getvalue()

    def export_jsonl(self):
        """Documents as JSON lines: id, text, metadata per line."""
        return "".join(json.dumps(
            {"id": i, "text": t, "metadata": self._metadata.get(i, {})},
            ensure_ascii=False) + "\n" for i, t in self._docs.items())

    def import_jsonl(self, text):
        """Add documents from JSON lines; returns new stable ids.

        Each line is {"text": ..., "metadata": {...}} (metadata
        optional) or a plain string. Ids in the file are ignored:
        imported documents always get fresh stable ids. The whole
        import is one transaction: one bad line imports nothing.
        """
        entries = []
        for line in text.splitlines():
            line = line.strip()
            if not line:
                continue
            entry = json.loads(line)
            if isinstance(entry, str):
                entries.append((entry, None))
            else:
                entries.append((entry["text"], entry.get("metadata")))
        for entry_text, _metadata in entries:
            _check_text(entry_text)
        ids = []
        with self.transaction():
            for entry_text, metadata in entries:
                ids.append(self.add_document(entry_text, metadata))
        return ids

    def diff(self, other):
        """Added, removed and changed ids versus another LiveIndex."""
        mine, theirs = self._docs, other._docs
        return {
            "added": sorted(set(mine) - set(theirs)),
            "removed": sorted(set(theirs) - set(mine)),
            "changed": sorted(i for i in set(mine) & set(theirs)
                              if mine[i] != theirs[i]),
        }

    def history_suggestions(self, prefix, limit=5):
        """Past successful queries starting with prefix, most used first."""
        counts = Counter(e["query"] for e in self._query_log
                         if not e["zero_result"]
                         and e["query"].lower().startswith(prefix.lower()))
        return [q for q, _n in counts.most_common(limit)]

    def search_with_rescue(self, query, k=10):
        """Search, and on zero results retry the corrected spelling."""
        results = self.search_explain(query, k)
        if results:
            return {"results": results, "rescued": False,
                    "corrected_query": None}
        info = self._index.suggest_query(query)
        if not info["changed"]:
            return {"results": [], "rescued": False,
                    "corrected_query": None}
        corrected = self.search_explain(info["corrected_query"], k)
        return {"results": corrected, "rescued": bool(corrected),
                "corrected_query": info["corrected_query"]}

    def vacuum(self):
        """Drop orphan metadata and rebuild; returns cleanup counts."""
        orphans = [i for i in self._metadata if i not in self._docs]
        for doc_id in orphans:
            del self._metadata[doc_id]
        self._rebuild()
        return {"orphan_metadata_removed": len(orphans),
                "documents": len(self._docs)}

    def save_search(self, name, query):
        """Bookmark a query under a name; returns the saved pair."""
        if not name.strip() or not query.strip():
            raise ValueError("name and query must be non-empty")
        self._saved_searches[name] = query
        return {"name": name, "query": query}

    def list_saved_searches(self):
        return dict(self._saved_searches)

    def run_saved_search(self, name, k=10):
        if name not in self._saved_searches:
            raise KeyError(f"no saved search named {name!r}")
        return self.search_query(self._saved_searches[name], k)

    def delete_saved_search(self, name):
        if name not in self._saved_searches:
            raise KeyError(f"no saved search named {name!r}")
        return self._saved_searches.pop(name)

    def group_results(self, results, field):
        """Group results by a metadata field, ungrouped last."""
        groups = {}
        for result in results:
            value = self._metadata.get(result["doc_id"], {}).get(field)
            groups.setdefault(value, []).append(result)
        return [{"value": value, "results": grouped}
                for value, grouped in sorted(
                    groups.items(),
                    key=lambda item: (item[0] is None, str(item[0])))]

    def export_results_csv(self, results):
        """Results as CSV text: rank, id, score, document."""
        buffer = io.StringIO()
        writer = csv.writer(buffer)
        writer.writerow(["rank", "doc_id", "score", "document"])
        for result in results:
            writer.writerow([result.get("rank"), result["doc_id"],
                             round(result.get("score", 0.0), 4),
                             result["document"]])
        return buffer.getvalue()

    def health_report(self):
        """One-screen index health: sizes, duplicates, zero queries."""
        stats = self.stats()
        integrity = self.verify_integrity()
        return {
            "documents": len(self._docs),
            "vocabulary": stats.get("document_vocab"),
            "duplicate_pairs": len(self.find_duplicates()),
            "integrity_ok": integrity["ok"],
            "snapshots": len(self._snapshots),
            "saved_searches": len(self._saved_searches),
            "zero_result_queries":
                self.query_stats()["zero_result_list"],
        }

    def backup(self, path):
        """Save compressed with gzip; load_backup restores it."""
        plain = str(path) + ".plain.json"
        self.save(plain)
        with open(plain, "rb") as source, gzip.open(path, "wb") as target:
            target.write(source.read())
        os.remove(plain)
        return path

    @classmethod
    def load_backup(cls, path):
        plain = str(path) + ".plain.json"
        with gzip.open(path, "rb") as source, open(plain, "wb") as target:
            target.write(source.read())
        try:
            return cls.load(plain)
        finally:
            os.remove(plain)

    def stats(self):
        out = self._index.stats()
        out.update({
            "live_documents": len(self._docs),
            "next_id": self._next_id,
            "queries_logged": len(self._query_log),
            "snapshots": len(self._snapshots),
            "undo_depth": len(self._undo_stack),
            "redo_depth": len(self._redo_stack),
            "changes_logged": len(self._change_log),
        })
        return out

    # -- persistence -------------------------------------------------
    def save(self, path):
        """Write documents, config and query log as plain JSON."""
        payload = {
            "version": SAVE_VERSION,
            "config": {
                "mode": self.mode,
                "budget": self.budget,
                "gamma": self.gamma,
                "source": self.source,
                "learned": self.learned,
                "learned_map": self.learned_map,
            },
            "next_id": self._next_id,
            "documents": [{"id": i, "text": t,
                           "metadata": self._metadata.get(i, {})}
                          for i, t in self._docs.items()],
            "query_log": self._query_log,
            "snapshots": self._snapshots,
            "change_log": self._change_log,
        }
        payload["checksum"] = _payload_checksum(payload)
        try:
            text = json.dumps(payload, ensure_ascii=False, indent=2)
        except TypeError as exc:
            raise ValueError(
                "learned/learned_map must be JSON-serialisable to save"
            ) from exc
        with open(path, "w", encoding="utf-8") as handle:
            handle.write(text)
        return path

    @classmethod
    def load(cls, path):
        """Rebuild a LiveIndex saved with save(). Ids stay stable."""
        with open(path, encoding="utf-8") as handle:
            payload = json.load(handle)
        if payload.get("version") != SAVE_VERSION:
            raise ValueError(
                f"unsupported save version: {payload.get('version')!r}")
        checksum = payload.pop("checksum", None)
        if checksum is not None and checksum != _payload_checksum(payload):
            raise ValueError(
                "save file checksum mismatch: file is corrupt or edited")
        config = payload.get("config", {})
        # Learned variants save as lists; restore (variant, p) tuples.
        learned = config.get("learned")
        if learned:
            learned = {word: [(v, p) for v, p in pairs]
                       for word, pairs in learned.items()}
        index = cls(mode=config.get("mode", "variant"),
                    budget=config.get("budget", 4),
                    gamma=config.get("gamma", 1.0),
                    learned=learned,
                    source=config.get("source", "both"),
                    learned_map=config.get("learned_map"))
        seen = set()
        for entry in payload.get("documents", []):
            doc_id = entry["id"]
            if doc_id in seen:
                raise ValueError(f"duplicate document id in save: {doc_id}")
            seen.add(doc_id)
            index._docs[doc_id] = _check_text(entry["text"])
            if entry.get("metadata"):
                index._metadata[doc_id] = dict(entry["metadata"])
        index._next_id = max(payload.get("next_id", 0),
                             (max(seen) + 1) if seen else 0)
        index._query_log = [dict(e) for e in payload.get("query_log", [])]
        # Older saves have no snapshots/change log; both default empty.
        # Undo/redo points are session-only and never saved.
        index._snapshots = copy.deepcopy(payload.get("snapshots", {}))
        index._change_log = copy.deepcopy(payload.get("change_log", []))
        index._rebuild()
        return index
