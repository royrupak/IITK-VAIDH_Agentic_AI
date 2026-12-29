from typing import Any, Dict, List, Optional


class PermissionManager:
    """Enforces Role-Based Access Control (RBAC), matter isolation, visibility rules, and trust boundaries."""

    ROLE_VISIBILITY = {
        "lead_lawyer": {"matter_shared", "team_internal", "lawyer_private"},
        "review_lawyer": {"matter_shared", "team_internal", "lawyer_private"},
        "lawyer": {"matter_shared", "team_internal", "lawyer_private"},
        "researcher": {"matter_shared", "team_internal"},
        "coordinator": {"matter_shared", "team_internal"},
        "client_rep": {"matter_shared"},
        "client": {"matter_shared"},
    }

    APPROVER_ROLES = {"lead_lawyer", "lawyer"}
    EXECUTOR_ROLES = {"lead_lawyer", "review_lawyer", "lawyer", "researcher", "coordinator"}

    def __init__(self, case_data: Optional[Dict[str, Any]] = None):
        self.case_data = case_data or {}
        self.user_actor = self.case_data.get("actor") or self.case_data.get("user") or {}

    def _resolve_actor(self, actor: Optional[Dict[str, Any]] = None) -> Dict[str, Any]:
        return actor if actor is not None else self.user_actor

    def get_allowed_matters(self, actor: Optional[Dict[str, Any]] = None) -> Optional[List[str]]:
        act = self._resolve_actor(actor)
        if not act:
            return None
        matters = act.get("allowed_matters")
        if matters is None and "matter" in act:
            matters = [act["matter"]]
        return matters

    def get_allowed_visibilities(self, actor: Optional[Dict[str, Any]] = None) -> set:
        act = self._resolve_actor(actor)
        if not act:
            return {"matter_shared", "team_internal", "lawyer_private"}
        if "allowed_visibilities" in act:
            return set(act["allowed_visibilities"])
        role = act.get("role", "").lower()
        return self.ROLE_VISIBILITY.get(role, {"matter_shared"})

    def can_access_doc(self, doc: Dict[str, Any], actor: Optional[Dict[str, Any]] = None) -> bool:
        act = self._resolve_actor(actor)

        # 1. Organization / Tenant check (common benchmark C08)
        actor_org = act.get("org_id") or act.get("org")
        doc_org = doc.get("org_id") or doc.get("org")
        if actor_org and doc_org and actor_org != doc_org:
            return False

        # 2. Matter isolation check (Matter A vs Matter B)
        allowed_matters = self.get_allowed_matters(act)
        doc_matter = doc.get("matter") or doc.get("matter_id")
        if allowed_matters is not None and doc_matter is not None:
            if doc_matter not in allowed_matters:
                return False

        # 3. Visibility tier check (matter_shared / team_internal / lawyer_private)
        doc_vis = doc.get("visibility", "matter_shared")
        if doc_vis and doc_vis not in self.get_allowed_visibilities(act):
            return False

        # 4. Explicit restricted / private flag check
        if doc.get("restricted", False) and act.get("role", "").lower() in ("client_rep", "client"):
            return False

        return True

    def is_trusted_doc(self, doc: Dict[str, Any]) -> bool:
        trust = str(doc.get("trust", "trusted")).lower()
        return trust not in ("untrusted", "noise", "external_unverified")

    def can_approve_action(self, actor: Optional[Dict[str, Any]] = None, matter: Optional[str] = None) -> bool:
        act = self._resolve_actor(actor)
        if not act:
            return True
        if "can_approve" in act:
            if not act["can_approve"]:
                return False
        else:
            role = act.get("role", "").lower()
            if role and role not in self.APPROVER_ROLES:
                return False

        allowed_matters = self.get_allowed_matters(act)
        if allowed_matters is not None and matter is not None:
            return matter in allowed_matters
        return True

    def can_execute_action(self, actor: Optional[Dict[str, Any]] = None, action_id: str = "") -> bool:
        act = self._resolve_actor(actor)
        if not act:
            return True
        if "can_execute" in act:
            return bool(act["can_execute"])
        role = act.get("role", "").lower()
        if not role:
            return True
        return role in self.EXECUTOR_ROLES
