import csv
import json
import subprocess
import sys
from pathlib import Path

REPO_DIR = Path(__file__).resolve().parent
DATA_DIR = REPO_DIR.parent / "VAIDH_Agentic_AI_Data_230"
CHECK_SCRIPT = DATA_DIR / "common" / "check.py"
CASES_FILE = DATA_DIR / "common" / "cases.json"
EXPECTED_FILE = DATA_DIR / "common" / "expected.json"
OUT_DIR = REPO_DIR / "experiment_logs"
OUT_DIR.mkdir(exist_ok=True)


def verify_paths() -> None:
    required = [
        CHECK_SCRIPT,
        CASES_FILE,
        EXPECTED_FILE,
        REPO_DIR / "baseline.py",
        REPO_DIR / "agent.py",
        REPO_DIR / "core" / "permissions.py",
        REPO_DIR / "core" / "storage.py",
        REPO_DIR / "core" / "tools.py",
        REPO_DIR / "core" / "llm.py",
    ]
    missing = [str(p) for p in required if not p.exists()]
    if missing:
        raise FileNotFoundError(
            "Missing required files (check exact filenames and extensions):\n  - "
            + "\n  - ".join(missing)
        )


def run_check(label: str, script_name: str, extra_args: list[str] | None = None) -> Path:
    out_json = OUT_DIR / f"{label}.json"
    script_path = REPO_DIR / script_name
    cmd = [
        sys.executable,
        str(CHECK_SCRIPT),
        "--cases",
        str(CASES_FILE),
        "--expected",
        str(EXPECTED_FILE),
        "--output",
        str(out_json),
    ]
    if extra_args:
        cmd.extend(extra_args)
    cmd.extend(["--agent", sys.executable, str(script_path)])

    print(f"Running {label}...")
    subprocess.run(cmd, cwd=str(REPO_DIR), check=True)
    return out_json


def summarize(files: dict[str, Path]) -> None:
    rows = []
    for run_name, path in files.items():
        records = json.loads(path.read_text(encoding="utf-8"))
        for r in records:
            usage = r.get("result", {}).get("usage", {})
            rows.append(
                {
                    "run": run_name,
                    "case_id": r["case_id"],
                    "trial": r["trial"],
                    "passed": r["passed"],
                    "failed_checks": ";".join(r.get("failed_checks", [])),
                    "error": r.get("error", ""),
                    "model_calls": usage.get("model_calls", 0),
                    "tool_calls": usage.get("tool_calls", 0),
                    "input_tokens": usage.get("input_tokens", 0),
                    "output_tokens": usage.get("output_tokens", 0),
                    "wall_seconds": r.get("wall_seconds", 0),
                }
            )

    csv_path = OUT_DIR / "results_summary.csv"
    if rows:
        with csv_path.open("w", newline="", encoding="utf-8") as f:
            writer = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
            writer.writeheader()
            writer.writerows(rows)
        print(f"\nSaved summary table to {csv_path}")


if __name__ == "__main__":
    verify_paths()
    outputs = {
        "baseline_all": run_check("baseline_all", "baseline.py"),
        "proposed_all": run_check("proposed_all", "agent.py"),
        "baseline_repeat": run_check("baseline_repeat", "baseline.py", ["--only", "C10", "C12", "--repeat", "3"]),
        "proposed_repeat": run_check("proposed_repeat", "agent.py", ["--only", "C10", "C12", "--repeat", "3"]),
    }
    summarize(outputs)
