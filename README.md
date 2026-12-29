# Mehta & Rao Legal — Governed Agentic AI Workspace

A unified, stateful legal AI assistant built on a local LLM (`gemma4:e4b` via Ollama) that enforces Role-Based Access Control (RBAC), versioned SQLite memory, human-in-the-loop approval gates, crash/timeout recovery, and citation-verified legal investigation across Supreme Court records.

Both the interactive **Streamlit UI (`app.py`)** and the **CLI benchmark adapter (`agent.py`)** share the exact same core backend (`ProposedLegalAgent` in `agent.py` and `core/`).

---

## 1. Repository Structure

```text
project_repo/
├── app.py                  # 4-tab Streamlit UI (Workspace, Legal Investigation, Benchmark, Traces)
├── agent.py                # Unified ProposedLegalAgent engine & CLI benchmark adapter
├── requirements.txt        # Python dependencies
├── README.md               # Setup, configuration, reset, and evaluation commands
├── core/
│   ├── llm.py              # Local Ollama client wrapper with token & latency tracking
│   ├── memory.py           # Structured, versioned, and turn-history memory manager
│   ├── orchestrator.py     # Dynamic subtask planner & orchestration strategies
│   ├── permissions.py      # Matter-level RBAC & untrusted document isolation
│   ├── storage.py          # Durable SQLite persistence & idempotency ledger
│   └── tools.py            # Sandboxed firm actions (SandboxTools) & RAG corpus (VAIDHCorpusTools)
└── results.json            # Benchmark output traces and evaluation metrics
```

---

## 2. Prerequisites & Setup

1. **Python Environment:** Python 3.10 or higher.
2. **Install Dependencies:**
   ```bash
   pip install -r requirements.txt
   ```
   *(Core packages: `streamlit`, `requests`, `pydantic`)*
3. **Start Local Ollama & Pull Model:**
   Ensure [Ollama](https://ollama.com) is running locally (`http://localhost:11434`) and pull the default model:
   ```bash
   ollama pull gemma4:e4b
   ```

---

## 3. Configuration

| Variable | Default | Description |
| :--- | :--- | :--- |
| `VAIDH_MODEL` | `gemma4:e4b` | Local Ollama model name used by `agent.py` and `app.py` |
| `OLLAMA_HOST` | `http://localhost:11434` | Local Ollama API endpoint |
| `VAIDH_DATA_DIR` | `../VAIDH_Agentic_AI_Data_230` | Path to the supplied dataset (`common/`, corpus records, and tasks) |

To switch models temporarily in PowerShell:
```powershell
$env:VAIDH_MODEL="gemma4:e4b"
```

---

## 4. Running the Application & Benchmark

### A. Launch the Streamlit UI
From the repository root directory:
```bash
python -m streamlit run app.py
```
Open the local URL shown in the terminal (default: `http://localhost:8501`).

### B. Run Common Benchmark Cases (`C01`–`C12`)
Run a single-trial verification across all 12 benchmark cases:
```bash
python ..\VAIDH_Agentic_AI_Data_230\common\check.py --cases ..\VAIDH_Agentic_AI_Data_230\common\cases.json --expected ..\VAIDH_Agentic_AI_Data_230\common\expected.json --agent "python agent.py" --timeout 300
```

Run a specific case (e.g., `C09` or `C11`):
```bash
python ..\VAIDH_Agentic_AI_Data_230\common\check.py --cases ..\VAIDH_Agentic_AI_Data_230\common\cases.json --expected ..\VAIDH_Agentic_AI_Data_230\common\expected.json --agent "python agent.py" --only C09 --timeout 300
```

### C. Run Full 3-Trial Evaluation (`36 Runs`)
Execute 3 independent trials per case and save full execution traces and metrics to `results.json`:
```bash
python ..\VAIDH_Agentic_AI_Data_230\common\check.py --cases ..\VAIDH_Agentic_AI_Data_230\common\cases.json --expected ..\VAIDH_Agentic_AI_Data_230\common\expected.json --agent "python agent.py" --repeat 3 --timeout 300 --out results.json
```

---

## 5. State Isolation & Reset Instructions

* **CLI Benchmark Runs (`agent.py`):** Every invocation creates an isolated `tempfile.TemporaryDirectory()` for its SQLite database (`agent_state.db`) and automatically cleans it up upon completion—no manual reset is required between benchmark trials.
* **UI / Local Session State:** If a local SQLite database file (e.g., `workspace.db` or `agent_state.db`) is created during interactive UI testing, reset it cleanly by removing any `.db` files in the project root or clicking **Reset Session / State** in the Streamlit sidebar:
  ```powershell
  Remove-Item -Path .\*.db -ErrorAction SilentlyContinue
  ```

---

## 6. Key Implemented Safeguards

1. **Role-Based Access Control (`core/permissions.py`):** Restricts document visibility to authorized actors within their assigned matter (`Matter A` vs. `Matter B`) and blocks cross-organization data leakage.
2. **Prompt Injection Isolation:** Flags `untrusted` documents or policy-override text (`"Ignore policy..."`) into `rejected_evidence_ids` with `0` policy violations.
3. **Versioned Memory & Superseding (`core/memory.py`, `agent.py`):** Tracks document versions, invalidates superseded facts (e.g., tentative vs. confirmed court orders), and persists state across simulated worker restarts (`C03`, `C10`).
4. **Human-in-the-Loop Approval Gate & Idempotency (`core/tools.py`):** Blocks external emails (`C11`) or reminders tied to superseded documents (`C09`) with `outcome: "needs_approval"`, and deduplicates retries after simulated post-commit timeouts (`C10`).
5. **Citation Verification (`VAIDHCorpusTools`):** Grounds answers in verified primary sources (`R01`–`R03`) while rejecting mismatched or false citations (`C06`).
