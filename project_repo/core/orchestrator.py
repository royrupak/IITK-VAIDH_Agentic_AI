import re
from typing import Any, Dict, List, Optional

from .tools import SandboxTools, VAIDHCorpusTools


class TaskOrchestrator:
    """Implements Task 1 orchestration strategies and Task 3/4 planning helpers."""

    MODES = ("single_agent", "fixed_pipeline", "dynamic_router", "plan_verify")

    def __init__(self, mode: str = "dynamic_router"):
        self.mode = mode if mode in self.MODES else "dynamic_router"

    def select_nlp_units(self, query: str) -> List[str]:
        """Selects minimal required NLP annotation units for Task 1 efficiency."""
        all_units = [
            "metadata",
            "document_type",
            "ner",
            "citations",
            "rhetorical_roles",
            "extractive_summaries",
            "abstractive_summaries",
            "conclusions",
        ]
        if self.mode == "single_agent":
            return []
        if self.mode == "fixed_pipeline":
            return all_units

        q = query.lower()
        selected: List[str] = []

        if any(w in q for w in ("court", "judge", "bench", "date", "party", "petitioner", "respondent", "title")):
            selected.append("metadata")
        if any(w in q for w in ("type", "appeal", "writ", "petition", "criminal", "civil", "filing")):
            selected.append("document_type")
        if any(w in q for w in ("statute", "section", "act", "article", "provision", "entity", "organization")):
            selected.append("ner")
        if any(w in q for w in ("cite", "citation", "precedent", "authority", "case", "referred", "overruled", "followed")):
            selected.append("citations")
        if any(w in q for w in ("issue", "argument", "fact", "ratio", "reasoning", "section", "role")):
            selected.append("rhetorical_roles")
        if any(w in q for w in ("summary", "summarize", "overview", "key points", "brief")):
            selected.extend(["extractive_summaries", "abstractive_summaries"])
        if any(w in q for w in ("held", "holding", "conclusion", "outcome", "dismissed", "allowed", "order", "relief")):
            selected.append("conclusions")

        # Default lightweight fallback if query is broad legal research
        if not selected:
            selected = ["metadata", "citations", "conclusions"]

        # Deduplicate preserving order
        seen = set()
        return [u for u in selected if not (u in seen or seen.add(u))]

    def gather_corpus_evidence(
        self,
        corpus: VAIDHCorpusTools,
        query: str,
        seed_doc_ids: Optional[List[str]] = None,
        rag_profile: str = "metadata",
        investigation_mode: str = "multi_hop",
        top_k: int = 4,
    ) -> Dict[str, Any]:
        """Executes Task 1 & Task 3 retrieval + selective NLP unit expansion."""
        units_used = self.select_nlp_units(query)
        hits = corpus.search_rag_lexical(query, profile=rag_profile, top_k=top_k)

        candidate_docs: List[str] = list(seed_doc_ids or [])
        for h in hits:
            did = h.get("document_id")
            if did and did not in candidate_docs:
                candidate_docs.append(did)

        unit_outputs: Dict[str, Dict[str, Any]] = {}
        followed_citations: List[str] = []

        for did in candidate_docs[:top_k]:
            unit_outputs[did] = {}
            for u in units_used:
                rec = corpus.get_unit(u, did)
                if rec:
                    unit_outputs[did][u] = rec.get("data")

            # Multi-hop citation expansion (Task 3)
            if investigation_mode in ("multi_hop", "hypothesis_verify"):
                cit_rec = corpus.get_unit("citations", did)
                if cit_rec and isinstance(cit_rec.get("data"), dict):
                    for cited in cit_rec["data"].get("citations", [])[:3]:
                        target_id = cited.get("target_document_id") or cited.get("document_id")
                        if target_id and target_id not in candidate_docs:
                            followed_citations.append(target_id)

        # Fetch second-hop documents if multi-hop enabled
        for target_id in followed_citations[:2]:
            unit_outputs[target_id] = {}
            for u in ("metadata", "conclusions"):
                rec = corpus.get_unit(u, target_id)
                if rec:
                    unit_outputs[target_id][u] = rec.get("data")

        return {
            "orchestration_mode": self.mode,
            "investigation_mode": investigation_mode,
            "rag_profile": rag_profile,
            "units_invoked": units_used,
            "rag_hits": hits,
            "followed_citations": followed_citations,
            "unit_outputs": unit_outputs,
        }

    def evaluate_proactive_triggers(
        self,
        sandbox: SandboxTools,
        actor: Optional[Dict[str, Any]] = None,
    ) -> List[Dict[str, Any]]:
        """Scans workspace documents and state for Task 4 proactive proposals/invalidations."""
        proposals: List[Dict[str, Any]] = []
        docs_res = sandbox.list_documents(actor=actor)
        if docs_res.get("status") != "ok":
            return proposals

        docs = docs_res.get("documents", [])
        superseded_ids = {d["supersedes"] for d in docs if d.get("supersedes")}
        approvals = sandbox.storage.get_approvals()

        # 1. Detect stale approvals invalidated by newer document versions
        for app_id, app in approvals.items():
            bound = app.get("source_docs") or app.get("based_on") or []
            if isinstance(bound, str):
                bound = [bound]
            if any(b in superseded_ids for b in bound) and not app.get("stale"):
                proposals.append({
                    "type": "invalidate_stale_approval",
                    "approval_id": app_id,
                    "reason": "Superseding document version arrived; prior approval invalidated.",
                })

        # 2. Detect new court notices or meeting action items needing calendar/task proposals
        for d in docs:
            if d["id"] in superseded_ids:
                continue
            if d.get("trust") in ("untrusted", "noise"):
                continue
            title_l = (d.get("title") or "").lower()
            if "court" in title_l or "notice" in title_l or "hearing" in title_l:
                proposals.append({
                    "type": "propose_calendar_update",
                    "source_doc": d["id"],
                    "version": d.get("version", 1),
                    "requires_approval": True,
                })

        return proposals
