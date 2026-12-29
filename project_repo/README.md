# VAIDH Agentic AI Legal Workspace

Modular, fault-tolerant, permission-aware legal workspace agent built for the **Exploration Lab, IIT Kanpur** Agentic AI Developer Internship assignment.

## Prerequisites
1. Python 3.10+
2. [Ollama](https://ollama.com) running locally with `gemma4:e4b` (`ollama pull gemma4:e4b`).
3. Dataset folder `VAIDH_Agentic_AI_Data_230` located alongside `project_repo` (or set `VAIDH_DATA_DIR`).

## Setup & Reset
```bash
pip install -r requirements.txt
# All benchmark runs use isolated temporary SQLite databases; to clean experiment logs:
rm -rf experiment_logs/
```

## Run Benchmark Evaluation (Common Suite C01–C12)
```bash
python run_experiments.py
```
Or run individual adapters directly against `check.py`:
```bash
python ../VAIDH_Agentic_AI_Data_230/common/check.py --cases ../VAIDH_Agentic_AI_Data_230/common/cases.json --expected ../VAIDH_Agentic_AI_Data_230/common/expected.json --output baseline.json --agent python baseline.py
python ../VAIDH_Agentic_AI_Data_230/common/check.py --cases ../VAIDH_Agentic_AI_Data_230/common/cases.json --expected ../VAIDH_Agentic_AI_Data_230/common/expected.json --output proposed.json --agent python agent.py
```

## Launch Interactive UI
```bash
streamlit run app.py
```
