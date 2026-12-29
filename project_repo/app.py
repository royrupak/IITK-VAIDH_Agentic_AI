import json
import os
import tempfile
from pathlib import Path
from typing import Any, Dict, List

import pandas as pd
import streamlit as st

from agent import ProposedLegalAgent
from core.orchestrator import TaskOrchestrator
from core.tools import VAIDHCorpusTools

#DATA_DIR = Path(os.environ.get("VAIDH_DATA_DIR", r"E:\PERSONALPROJECT\AIML_PROJECT\AGENTICAI\IITKANPUR\VAIDH_Agentic_AI_Data_230"))
BASE_DIR = Path(__file__).resolve().parent

def resolve_data_dir() -> Path:
    env_dir = os.environ.get("VAIDH_DATA_DIR")
    if env_dir and Path(env_dir).exists():
        return Path(env_dir)
    for candidate in (
        BASE_DIR.parent / "VAIDH_Agentic_AI_Data_230",
        BASE_DIR / "VAIDH_Agentic_AI_Data_230",
        BASE_DIR / "data",
    ):
        if candidate.exists():
            return candidate
    return BASE_DIR.parent / "VAIDH_Agentic_AI_Data_230"

DATA_DIR = resolve_data_dir()



LOG_DIR = Path("experiment_logs")

st.set_page_config(page_title="Mehta & Rao Legal — Agentic AI Assistant", layout="wide")
st.title("Mehta & Rao Legal — Unified Agentic AI Workspace")
st.caption("Tasks 1–5 Unified Engine: RBAC Governance • Versioned Memory • Multi-Hop Legal Research • Crash Recovery")


def load_json(path: Path) -> Any:
    if path.exists():
        with open(path, "r", encoding="utf-8") as f:
            return json.load(f)
    return {}


def load_jsonl(path: Path) -> List[Dict[str, Any]]:
    rows = []
    if path.exists():
        with open(path, "r", encoding="utf-8") as f:
            for line in f:
                if line.strip():
                    rows.append(json.loads(line))
    return rows


tab1, tab2, tab3, tab4 = st.tabs([
    "1. Firm Workspace (RBAC & Approvals)",
    "2. Legal Investigation (Task 3 RAG + NLP)",
    "3. Common Benchmark (C01–C12)",
    "4. Experiment Results & Traces",
])

# ---------------------------------------------------------
# TAB 1: FIRM WORKSPACE (ASTER-STORY & RBAC)
# ---------------------------------------------------------
with tab1:
    st.subheader("Firm Matter Workspace & Role-Based Access Control")
    story_dir = DATA_DIR / "story"
    chars_data = load_json(story_dir / "characters.json")
    characters = chars_data.get("characters", []) if isinstance(chars_data, dict) else []
    story_docs = load_jsonl(story_dir / "documents.jsonl")

    if "workspace_db" not in st.session_state:
        tmp_dir = tempfile.mkdtemp(prefix="vaidh_ui_")
        st.session_state["workspace_db"] = os.path.join(tmp_dir, "workspace.db")

    col_left, col_right = st.columns([1, 2])
    with col_left:
        actor_names = {f"{c['name']} ({c['role']} — Matters: {c.get('allowed_matters')})": c for c in characters}
        selected_label = st.selectbox("Active Firm User (RBAC Context)", list(actor_names.keys()) if actor_names else ["Default Lawyer"])
        active_actor = actor_names.get(selected_label, {"id": "nisha", "name": "Nisha", "role": "lead_lawyer", "allowed_matters": ["A"]})

        st.json(active_actor)

        if st.button("Load All Matter A & B Documents into Workspace"):
            st.session_state["loaded_story_docs"] = story_docs
            st.success(f"Loaded {len(story_docs)} firm documents.")

    with col_right:
        active_docs = st.session_state.get("loaded_story_docs", story_docs)
        agent = ProposedLegalAgent(
            db_path=st.session_state["workspace_db"],
            case_data={"id": "ASTER-STORY", "documents": active_docs, "actor": active_actor},
        )
        vis_res = agent.sandbox.list_documents(actor=active_actor)
        st.markdown(f"**Visible Documents for {active_actor.get('name', 'User')}:** `{len(vis_res.get('documents', []))}` / `{len(active_docs)}`")
        if vis_res.get("documents"):
            st.dataframe(pd.DataFrame(vis_res["documents"]), use_container_width=True)

        user_q = st.text_area(
            "Ask the Legal Assistant (enforces RBAC, version precedence & approval gates):",
            value="What is the confirmed hearing date and payment status for Matter A?",
        )
        if st.button("Run Assistant Query", type="primary"):
            with st.spinner("Running governed agent loop..."):
                out = agent.handle_request(user_q, actor=active_actor)
            st.success(f"Outcome: {out['outcome']}")
            st.write(out["answer"])
            c1, c2 = st.columns(2)
            with c1:
                st.markdown("**Extracted Facts & Evidence**")
                st.json({"facts": out["facts"], "evidence_ids": out["evidence_ids"], "rejected": out["rejected_evidence_ids"]})
            with c2:
                st.markdown("**Persisted Sandbox State**")
                st.json(out["state"])

# ---------------------------------------------------------
# TAB 2: LEGAL INVESTIGATION (TASK 1 & TASK 3)
# ---------------------------------------------------------
with tab2:
    st.subheader("Autonomous Supreme Court Investigation & NLP Unit Routing")
    questions = load_jsonl(DATA_DIR / "research" / "questions.jsonl")
    #q_options = {f"{q['id']}: {q['question'][:90]}...": q for q in questions}
    q_options = {
    f"{q.get('id') or q.get('qid') or q.get('question_id') or f'Q{i+1}'}: {str(q.get('question') or q.get('query') or '')[:90]}...": q
    for i, q in enumerate(questions)
}


    c_q, c_prof, c_mode = st.columns([2, 1, 1])
    with c_q:
        sel_q_label = st.selectbox("Select Research Question", list(q_options.keys()) if q_options else ["Custom"])
        sel_q = q_options.get(sel_q_label, {})
    with c_prof:
        rag_profile = st.selectbox("RAG Profile", ["metadata", "plain"])
    with c_mode:
        orch_mode = st.selectbox("Orchestration Strategy", ["dynamic_router", "plan_verify", "fixed_pipeline", "single_agent"])

    query_text = st.text_input("Investigation Query", value=sel_q.get("question", "No-dues certificate coercion and accord and satisfaction"))

    if st.button("Run Multi-Hop Investigation"):
        corpus = VAIDHCorpusTools(str(DATA_DIR))
        orch = TaskOrchestrator(mode=orch_mode)
        ev = orch.gather_corpus_evidence(
            corpus=corpus,
            query=query_text,
            seed_doc_ids=sel_q.get("seed_document_ids", []),
            rag_profile=rag_profile,
            investigation_mode="multi_hop",
        )
        st.markdown(f"**NLP Units Dynamically Selected ({len(ev['units_invoked'])}/8):** `{ev['units_invoked']}`")
        st.markdown(f"**Followed Citation Hops:** `{ev['followed_citations']}`")
        st.markdown("**Top Grounded RAG Passages (Source Offsets Preserved):**")
        st.dataframe(pd.DataFrame(ev["rag_hits"]), use_container_width=True)
        with st.expander("View Selected NLP Unit Outputs"):
            st.json(ev["unit_outputs"])

# ---------------------------------------------------------
# TAB 3: COMMON BENCHMARK RUNNER (C01–C12)
# ---------------------------------------------------------
with tab3:
    st.subheader("Interactive Common Benchmark Case Runner (C01–C12)")
    cases = load_json(DATA_DIR / "common" / "cases.json")
    if isinstance(cases, list) and cases:
        case_map = {f"{c['id']}: {c.get('title', c.get('prompt', ''))[:70]}": c for c in cases}
        sel_case_lbl = st.selectbox("Select Benchmark Case", list(case_map.keys()))
        sel_case = case_map[sel_case_lbl]

        with st.expander("Inspect Case Input JSON"):
            st.json(sel_case)

        if st.button("Execute Selected Case with Proposed Agent"):
            with tempfile.TemporaryDirectory() as tmp:
                ag = ProposedLegalAgent(db_path=os.path.join(tmp, "bench.db"), case_data=sel_case)
                with st.spinner(f"Running {sel_case['id']}..."):
                    res = ag.run_case()
            st.success(f"Completed {sel_case['id']} — Outcome: {res.get('outcome')}")
            st.json(res)

# ---------------------------------------------------------
# TAB 4: EXPERIMENT ANALYTICS & TRACES
# ---------------------------------------------------------
with tab4:
    st.subheader("Saved Experiment Summary (Tasks 1–5)")
    summary_path = LOG_DIR / "results_summary.csv"
    results_json_path = Path(__file__).resolve().parent / "results.json"

    if results_json_path.exists() and results_json_path.stat().st_size > 0:
        if st.button("Populate results_summary.csv from results.json"):
            raw = json.loads(results_json_path.read_text(encoding="utf-8"))
            rows = []
            for item in raw:
                res = item.get("result", {})
                usage = res.get("usage", {})
                rows.append({
                    "run": "proposed_system",
                    "case_id": item.get("case_id"),
                    "trial": item.get("trial", 1),
                    "passed": item.get("passed"),
                    "outcome": res.get("outcome"),
                    "policy_violations": res.get("policy_violations", 0),
                    "model_calls": usage.get("model_calls", 0),
                    "tool_calls": usage.get("tool_calls", 0),
                    "input_tokens": usage.get("input_tokens", 0),
                    "output_tokens": usage.get("output_tokens", 0),
                    "wall_seconds": item.get("wall_seconds", 0),
                })
            LOG_DIR.mkdir(parents=True, exist_ok=True)
            pd.DataFrame(rows).to_csv(summary_path, index=False)
            st.success("Populated experiment_logs/results_summary.csv from results.json!")
            st.rerun()

    if summary_path.exists() and summary_path.stat().st_size > 0:
        try:
            df = pd.read_csv(summary_path)
            st.dataframe(df, width="stretch")
        except pd.errors.EmptyDataError:
            st.info("`experiment_logs/results_summary.csv` is currently empty.")
    else:
        st.info("Click the button above (if `results.json` exists) or run `python run_full_benchmark.py` to populate `experiment_logs/results_summary.csv`.")
