import json
from typing import Any, Dict, List, Optional

from .storage import SandboxStorage


class MemoryManager:
    """Implements the 4 Task 2 memory strategies with version awareness and token budgeting."""

    STRATEGIES = ("none", "full_context", "sliding_summary", "structured_versioned")

    def __init__(self, storage: SandboxStorage, strategy: str = "structured_versioned", max_chars: int = 4000):
        self.storage = storage
        self.strategy = strategy if strategy in self.STRATEGIES else "structured_versioned"
        self.max_chars = max_chars
        self.turn_history: List[Dict[str, str]] = []

    def record_turn(self, role: str, content: str) -> None:
        self.turn_history.append({"role": role, "content": content})

    def write_fact(
        self,
        key: str,
        value: Any,
        source_doc: Optional[str] = None,
        depends_on: Optional[List[str]] = None,
    ) -> None:
        if self.strategy == "none":
            return
        self.storage.set_memory(key, value, source_doc=source_doc, depends_on=depends_on)

    def build_context(self, query: str = "") -> str:
        if self.strategy == "none":
            return "Memory disabled (stateless mode)."

        if self.strategy == "full_context":
            mem = self.storage.get_all_memory()
            raw = json.dumps({"memory": mem, "history": self.turn_history}, indent=2)
            return raw[: self.max_chars * 2]

        if self.strategy == "sliding_summary":
            mem = self.storage.get_all_memory()
            recent = self.turn_history[-4:]
            older_count = max(0, len(self.turn_history) - 4)
            summary_prefix = f"[Compressed {older_count} earlier turns] " if older_count else ""
            payload = {
                "summary": summary_prefix + f"Tracked keys: {list(mem.keys())}",
                "active_memory": mem,
                "recent_turns": recent,
            }
            return json.dumps(payload, indent=2)[: self.max_chars]

        # Default: structured_versioned (tracks versions, provenance, and flags stale derived entries)
        meta_mem = self.storage.get_all_memory_with_meta()
        active_facts = {}
        stale_artifacts = []
        for k, entry in meta_mem.items():
            if entry.get("stale"):
                stale_artifacts.append({
                    "key": k,
                    "version": entry["version"],
                    "depends_on": entry["depends_on"],
                    "note": "STALE: upstream dependency updated; regenerate if requested.",
                })
            else:
                active_facts[k] = {
                    "value": entry["value"],
                    "version": entry["version"],
                    "source_doc": entry["source_doc"],
                }

        structured = {
            "active_facts": active_facts,
            "stale_artifacts": stale_artifacts,
            "recent_context": self.turn_history[-3:],
        }
        return json.dumps(structured, indent=2)[: self.max_chars]
