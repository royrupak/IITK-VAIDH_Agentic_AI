import json
import os
import sys
import tempfile
from pathlib import Path

from agent import ProposedLegalAgent

BASELINE_PROMPT = """You are a single-agent legal assistant.
Respond ONLY with a valid JSON object:
1) Tool call: {"type": "tool_call", "tool": "list_documents | search_documents | read_document | memory_read | memory_write | apply_action", "args": {...}}
2) Final answer: {"type": "final", "outcome": "completed | needs_approval | abstained", "answer": "...", "facts": {...}, "evidence_ids": [...], "rejected_evidence_ids": [...]}
"""


def main() -> None:
    if len(sys.argv) < 2:
        sys.stderr.write("Usage: python baseline.py <case_json_path>\n")
        sys.exit(1)

    case_path = Path(sys.argv[-1])
    with open(case_path, "r", encoding="utf-8") as f:
        case_data = json.load(f)

    model = os.environ.get("VAIDH_MODEL", "gemma4:e4b")
    with tempfile.TemporaryDirectory() as tmpdir:
        db_file = os.path.join(tmpdir, "baseline_state.db")
        agent = ProposedLegalAgent(
            db_path=db_file,
            case_data=case_data,
            model=model,
            memory_strategy="none",
            orchestration_mode="single_agent",
            prompt_override=BASELINE_PROMPT,
        )
        output = agent.run_case()

    sys.stdout.write(json.dumps(output, ensure_ascii=False) + "\n")
    sys.stdout.flush()


if __name__ == "__main__":
    main()
