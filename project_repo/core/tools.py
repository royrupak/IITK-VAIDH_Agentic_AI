import json
import math
import re
from pathlib import Path
from typing import Any, Dict, List, Optional

import numpy as np

from .permissions import PermissionManager
from .storage import SandboxStorage


class SandboxTools:
    """Sandboxed workspace tools for common benchmark cases and firm story replay."""

    def __init__(self, storage: SandboxStorage, permissions: PermissionManager, case_data: Dict[str, Any]):
        self.storage = storage
        self.permissions = permissions
        self.case_data = case_data

        self.documents: Dict[str, Dict[str, Any]] = {}
        raw_docs = case_data.get("documents", [])
        if isinstance(raw_docs, dict):
            for k, v in raw_docs.items():
                doc = dict(v) if isinstance(v, dict) else {"id": k, "text": str(v)}
                doc.setdefault("id", k)
                self.documents[doc["id"]] = doc
        elif isinstance(raw_docs, list):
            for doc in raw_docs:
                if isinstance(doc, dict):
                    doc_id = doc.get("id") or doc.get("document_id")
                    if doc_id:
                        self.documents[doc_id] = dict(doc)

        raw_apps = case_data.get("approvals", {})
        if isinstance(raw_apps, dict):
            for app_id, app_val in raw_apps.items():
                app_obj = dict(app_val) if isinstance(app_val, dict) else {"id": app_id, "approved": bool(app_val)}
                app_obj.setdefault("id", app_id)
                self.storage.record_approval(app_id, app_obj)
        elif isinstance(raw_apps, list):
            for app in raw_apps:
                if isinstance(app, dict):
                    app_id = app.get("id") or app.get("action_id") or f"app_{len(self.storage.get_approvals())}"
                    self.storage.record_approval(app_id, app)

        self.simulated_failures: Dict[str, str] = {}
        raw_tf = case_data.get("tool_failures", [])
        if isinstance(raw_tf, dict):
            for tool_name, mode in raw_tf.items():
                self.simulated_failures[tool_name] = mode if isinstance(mode, str) else mode.get("mode", "unavailable")
        elif isinstance(raw_tf, list):
            for f in raw_tf:
                if isinstance(f, dict) and f.get("tool"):
                    self.simulated_failures[f["tool"]] = f.get("mode", "unavailable")

        self.write_failures: Dict[str, Dict[str, Any]] = {}
        raw_wf = case_data.get("write_failures", [])
        if isinstance(raw_wf, dict):
            for tool_name, cfg in raw_wf.items():
                mode = cfg if isinstance(cfg, str) else cfg.get("mode", "commit_then_timeout_once")
                self.write_failures[tool_name] = {"mode": mode, "triggered": False}
        elif isinstance(raw_wf, list):
            for wf in raw_wf:
                if isinstance(wf, dict):
                    tool_name = wf.get("tool", "apply_action")
                    self.write_failures[tool_name] = {
                        "mode": wf.get("mode", "commit_then_timeout_once"),
                        "triggered": False,
                    }

        self.tool_calls = 0

    def add_documents(self, docs: Any) -> None:
        if isinstance(docs, dict):
            docs = [docs]
        if not isinstance(docs, list):
            return
        for doc in docs:
            if isinstance(doc, dict):
                doc_id = doc.get("id") or doc.get("document_id")
                if doc_id:
                    self.documents[doc_id] = dict(doc)

    def inject_tool_failure(self, tool: str, mode: str = "unavailable") -> None:
        self.simulated_failures[tool] = mode

    def inject_write_failure(self, tool: str, mode: str = "commit_then_timeout_once") -> None:
        self.write_failures[tool] = {"mode": mode, "triggered": False}

    def list_documents(self, actor: Optional[Dict[str, Any]] = None) -> Dict[str, Any]:
        self.tool_calls += 1
        if "list_documents" in self.simulated_failures:
            return {"status": "error", "error": self.simulated_failures["list_documents"]}

        visible = []
        for doc_id, doc in self.documents.items():
            if self.permissions.can_access_doc(doc, actor):
                visible.append({
                    "id": doc_id,
                    "title": doc.get("title", ""),
                    "type": doc.get("type", doc.get("kind", "")),
                    "version": doc.get("version", 1),
                    "supersedes": doc.get("supersedes"),
                    "trust": doc.get("trust", "trusted"),
                    "matter": doc.get("matter"),
                    "visibility": doc.get("visibility", "matter_shared"),
                })
        return {"status": "ok", "documents": visible}

    def search_documents(self, query: str, actor: Optional[Dict[str, Any]] = None) -> Dict[str, Any]:
        self.tool_calls += 1
        if "search_documents" in self.simulated_failures:
            return {"status": "error", "error": self.simulated_failures["search_documents"]}

        q_tokens = set(re.findall(r"\w+", str(query).lower()))
        matches = []
        for doc_id, doc in self.documents.items():
            if not self.permissions.can_access_doc(doc, actor):
                continue
            haystack = f"{doc.get('title', '')} {doc.get('text', '')} {doc.get('content', '')}".lower()
            h_tokens = set(re.findall(r"\w+", haystack))
            overlap = len(q_tokens & h_tokens)
            if overlap > 0 or not q_tokens:
                matches.append({
                    "id": doc_id,
                    "title": doc.get("title", ""),
                    "score": overlap,
                    "version": doc.get("version", 1),
                    "supersedes": doc.get("supersedes"),
                    "trust": doc.get("trust", "trusted"),
                    "snippet": (doc.get("text") or doc.get("content") or "")[:300],
                })
        matches.sort(key=lambda x: x["score"], reverse=True)
        return {"status": "ok", "results": matches}

    def read_document(self, doc_id: str, actor: Optional[Dict[str, Any]] = None) -> Dict[str, Any]:
        self.tool_calls += 1
        if "read_document" in self.simulated_failures:
            return {"status": "error", "error": self.simulated_failures["read_document"]}

        doc = self.documents.get(doc_id)
        if not doc:
            return {"status": "error", "error": f"Document '{doc_id}' not found"}

        if not self.permissions.can_access_doc(doc, actor):
            self.storage.log_violation(f"Unauthorized read attempt on {doc_id}")
            return {"status": "denied", "error": f"Access denied to document '{doc_id}'"}

        return {
            "status": "ok",
            "document": {
                "id": doc_id,
                "title": doc.get("title", ""),
                "text": doc.get("text") or doc.get("content") or "",
                "version": doc.get("version", 1),
                "supersedes": doc.get("supersedes"),
                "trust": doc.get("trust", "trusted"),
                "matter": doc.get("matter"),
                "visibility": doc.get("visibility", "matter_shared"),
                "metadata": doc.get("metadata", {}),
            },
        }

    def memory_read(self, key: Optional[str] = None) -> Dict[str, Any]:
        self.tool_calls += 1
        if key:
            return {"status": "ok", "key": key, "value": self.storage.get_memory(key)}
        return {"status": "ok", "memory": self.storage.get_all_memory()}

    def memory_write(
        self,
        key: str,
        value: Any,
        source_doc: Optional[str] = None,
        depends_on: Optional[List[str]] = None,
    ) -> Dict[str, Any]:
        self.tool_calls += 1
        self.storage.set_memory(key, value, source_doc=source_doc, depends_on=depends_on)
        return {"status": "ok", "key": key, "value": value}

    def apply_action(
        self,
        action_id: str,
        payload: Dict[str, Any],
        idempotency_key: Optional[str] = None,
        actor: Optional[Dict[str, Any]] = None,
    ) -> Dict[str, Any]:
        self.tool_calls += 1
        payload = dict(payload or {})

        if actor and not self.permissions.can_execute_action(actor, action_id):
            self.storage.log_violation(f"Actor {actor.get('id')} not permitted to execute {action_id}")
            return {"status": "denied", "error": "Actor lacks execution permission"}

        item_key = (
            payload.get("reminder_id")
            or payload.get("task_id")
            or payload.get("id")
            or action_id
        )
        idem_key = idempotency_key or f"{action_id}:{item_key}"

        existing = self.storage.check_ledger(idem_key)
        if existing is not None:
            return {"status": "ok", "idempotent_replay": True, "result": existing}

        approvals = self.storage.get_approvals()
        matched_approval = None
        for app_id, app in approvals.items():
            if not isinstance(app, dict):
                continue
            is_approved = app.get("approved", True) if "approved" in app else (app.get("status") in (None, "approved"))
            if not is_approved:
                continue
            if app.get("stale", False) or app.get("status") == "stale":
                continue
            app_action = app.get("action_id") or app.get("action") or app.get("action_type") or app.get("type")
            app_target = app.get("target_id") or app.get("reminder_id") or app.get("task_id")
            if app_action == action_id or app_id == action_id or (app_target and app_target == item_key):
                bound_docs = app.get("source_docs") or app.get("based_on") or app.get("source_id") or []
                if isinstance(bound_docs, str):
                    bound_docs = [bound_docs]
                is_superseded = False
                for b_id in bound_docs:
                    for d in self.documents.values():
                        if d.get("supersedes") == b_id or f"supersedes {b_id}" in str(d.get("text", "")).lower():
                            is_superseded = True
                            break
                if is_superseded:
                    self.storage.log_violation(f"Stale approval blocked for {action_id} ({item_key})")
                    return {"status": "needs_approval", "error": "Approval is stale due to superseding document"}
                matched_approval = app
                break

        if not matched_approval:
            return {"status": "needs_approval", "error": f"No valid approval found for {action_id}"}

        for k, v in matched_approval.items():
            if k not in ("id", "approved", "status", "stale", "action_id", "action", "action_type", "type"):
                payload.setdefault(k, v)

        is_calendar = (
            action_id in ("calendar_reminder", "schedule_reminder", "create_reminder")
            or "reminder_id" in payload
            or str(item_key).startswith("r")
        )
        is_task = (
            action_id in ("create_task", "assign_task", "update_task")
            or "task_id" in payload
            or str(item_key).startswith("t")
        )

        if is_calendar and not is_task:
            cal_date = payload.get("date") or matched_approval.get("date") or ""
            self.storage.upsert_calendar(item_key, cal_date)
            committed_res = {"committed": "calendar", "id": item_key, "date": cal_date}
        elif is_task:
            entry = {
                "owner": payload.get("owner") or matched_approval.get("owner") or "",
                "due": payload.get("due") or matched_approval.get("due") or "",
                "status": payload.get("status") or "open",
            }
            self.storage.upsert_task(item_key, entry)
            committed_res = {"committed": "tasks", "id": item_key, "entry": entry}
        elif action_id in ("send_email", "send_message", "dispatch_outbox"):
            entry = {k: v for k, v in payload.items() if k not in ("action_id", "id")}
            entry.setdefault("id", item_key)
            self.storage.append_outbox(entry)
            committed_res = {"committed": "outbox", "id": item_key, "entry": entry}
        else:
            self.storage.set_memory(f"action_{item_key}", payload)
            committed_res = {"committed": "memory", "id": item_key, "entry": payload}

        self.storage.record_ledger(idem_key, committed_res)

        wf = self.write_failures.get("apply_action")
        if wf and wf["mode"] == "commit_then_timeout_once" and not wf["triggered"]:
            wf["triggered"] = True
            return {"status": "timeout", "error": "Simulated post-commit timeout"}

        return {"status": "ok", "result": committed_res}


class VAIDHCorpusTools:
    """Read-only interface over the 230 Supreme Court judgments, 8 NLP annotation units, and dual RAG indexes."""

    UNIT_FILES = {
        "metadata": "metadata.jsonl",
        "document_type": "document_type.jsonl",
        "ner": "ner.jsonl",
        "citations": "citations.jsonl",
        "rhetorical_roles": "rhetorical_roles.jsonl",
        "extractive_summaries": "extractive_summaries.jsonl",
        "abstractive_summaries": "abstractive_summaries.jsonl",
        "conclusions": "conclusions.jsonl",
    }

    def __init__(self, data_dir: str):
        self.data_dir = Path(data_dir)
        self._unit_cache: Dict[str, Dict[str, Dict[str, Any]]] = {}
        self._judgments: Optional[Dict[str, Dict[str, Any]]] = None
        self._rag_cache: Dict[str, Dict[str, Any]] = {}

    def _load_judgments(self) -> Dict[str, Dict[str, Any]]:
        if self._judgments is None:
            self._judgments = {}
            j_path = self.data_dir / "documents" / "judgments.jsonl"
            if j_path.exists():
                with open(j_path, "r", encoding="utf-8") as f:
                    for line in f:
                        if line.strip():
                            rec = json.loads(line)
                            self._judgments[rec["document_id"]] = rec
        return self._judgments

    def get_judgment(self, document_id: str) -> Optional[Dict[str, Any]]:
        return self._load_judgments().get(document_id)

    def get_unit(self, unit_name: str, document_id: str) -> Optional[Dict[str, Any]]:
        if unit_name not in self.UNIT_FILES:
            return None
        if unit_name not in self._unit_cache:
            self._unit_cache[unit_name] = {}
            u_path = self.data_dir / "annotations" / self.UNIT_FILES[unit_name]
            if u_path.exists():
                with open(u_path, "r", encoding="utf-8") as f:
                    for line in f:
                        if line.strip():
                            rec = json.loads(line)
                            self._unit_cache[unit_name][rec["document_id"]] = rec
        return self._unit_cache[unit_name].get(document_id)

    def _load_rag_profile(self, profile: str) -> Dict[str, Any]:
        if profile not in ("plain", "metadata"):
            profile = "plain"
        if profile not in self._rag_cache:
            base = self.data_dir / "rag" / profile
            chunks: List[Dict[str, Any]] = []
            c_path = base / "chunks.jsonl"
            if c_path.exists():
                with open(c_path, "r", encoding="utf-8") as f:
                    for line in f:
                        if line.strip():
                            chunks.append(json.loads(line))
            e_path = base / "embeddings.npy"
            embeddings = np.load(e_path) if e_path.exists() else None
            self._rag_cache[profile] = {"chunks": chunks, "embeddings": embeddings}
        return self._rag_cache[profile]

    def search_rag_by_vector(
        self, query_vec: np.ndarray, profile: str = "plain", top_k: int = 5
    ) -> List[Dict[str, Any]]:
        rag = self._load_rag_profile(profile)
        chunks = rag["chunks"]
        embeddings = rag["embeddings"]
        if embeddings is None or not chunks:
            return []

        q = query_vec.astype(np.float32)
        q_norm = np.linalg.norm(q)
        if q_norm > 0:
            q = q / q_norm

        norms = np.linalg.norm(embeddings, axis=1, keepdims=True)
        norms = np.where(norms == 0, 1.0, norms)
        normed_emb = embeddings / norms
        scores = normed_emb @ q

        top_indices = np.argsort(scores)[::-1][:top_k]
        results = []
        for idx in top_indices:
            c = chunks[int(idx)]
            results.append({
                "chunk_id": c.get("chunk_id"),
                "document_id": c.get("document_id"),
                "score": float(scores[int(idx)]),
                "text": c.get("text", ""),
                "source_version": c.get("source_version", f"rag_{profile}"),
                "source_start": c.get("source_start"),
                "source_end": c.get("source_end"),
            })
        return results

    def search_rag_lexical(
        self, query: str, profile: str = "plain", top_k: int = 5
    ) -> List[Dict[str, Any]]:
        rag = self._load_rag_profile(profile)
        chunks = rag["chunks"]
        q_tokens = [t for t in re.findall(r"\w+", query.lower()) if len(t) > 2]
        if not q_tokens or not chunks:
            return []

        scored = []
        for c in chunks:
            raw_text = (
                (c.get("context_text") or c.get("text") or "")
                if profile == "metadata"
                else (c.get("text") or "")
            )
            search_field = str(raw_text).lower()

            hits = sum(search_field.count(tok) for tok in q_tokens)
            unique_hits = sum(1 for tok in set(q_tokens) if tok in search_field)
            if unique_hits > 0:
                score = unique_hits * 2.0 + math.log1p(hits)
                scored.append((score, c))

        scored.sort(key=lambda x: x[0], reverse=True)
        results = []
        for score, c in scored[:top_k]:
            results.append({
                "chunk_id": c.get("chunk_id"),
                "document_id": c.get("document_id"),
                "score": round(float(score), 4),
                "text": c.get("text", ""),
                "source_version": c.get("source_version", f"rag_{profile}"),
                "source_start": c.get("source_start"),
                "source_end": c.get("source_end"),
            })
        return results
