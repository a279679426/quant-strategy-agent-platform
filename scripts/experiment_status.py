from __future__ import annotations

import json
import os
from datetime import datetime, timezone
from pathlib import Path

import pandas as pd


PROJECT_ROOT = Path(__file__).resolve().parents[1]
OUTPUT_DIR = PROJECT_ROOT / "docs" / "hs300-formal-experiments"
TABLE_DIR = OUTPUT_DIR / "tables"
RAW_DIR = OUTPUT_DIR / "raw"
STATUS_PATH = OUTPUT_DIR / "STATUS.json"
PID_PATH = OUTPUT_DIR / "background.pid"


def process_running(pid: int | None) -> bool:
    if not pid:
        return False
    try:
        os.kill(pid, 0)
        return True
    except OSError:
        return False


def table_summary(path: Path) -> dict:
    if not path.exists():
        return {"exists": False, "rows": 0}
    frame = pd.read_csv(path)
    result = {"exists": True, "rows": int(len(frame)), "updated_at": path.stat().st_mtime}
    if "test_return_improvement" in frame.columns:
        result.update(
            {
                "mean_test_return_improvement": round(
                    float(frame["test_return_improvement"].mean()), 4
                ),
                "nonnegative_test_return_rows": int(
                    (frame["test_return_improvement"] >= 0).sum()
                ),
            }
        )
    return result


def main() -> None:
    pid = None
    if PID_PATH.exists():
        try:
            pid = int(PID_PATH.read_text(encoding="utf-8").strip())
        except ValueError:
            pid = None
    expected = {
        "pilot": TABLE_DIR / "pilot_results.csv",
        "agent_optimization": TABLE_DIR / "agent_optimization_results.csv",
        "traditional_search": TABLE_DIR / "search_baseline_results.csv",
        "rolling_pilot": TABLE_DIR / "rolling_validation_results.csv",
        "ablation_pilot": TABLE_DIR / "ablation_results.csv",
        "robust_selection": TABLE_DIR / "robust_selection_results.csv",
        "robust_rolling": TABLE_DIR / "robust_rolling_results.csv",
        "robust_ablation": TABLE_DIR / "robust_ablation_results.csv",
        "positive_portfolio": TABLE_DIR / "positive_portfolio_metrics.csv",
    }
    tables = {name: table_summary(path) for name, path in expected.items()}
    complete = all(item["exists"] for item in tables.values())
    failures = sorted(path.name for path in RAW_DIR.glob("llm_*_failure.json"))
    status = {
        "status": "complete" if complete else ("running" if process_running(pid) else "incomplete"),
        "checked_at_utc": datetime.now(timezone.utc).isoformat(),
        "pid": pid,
        "process_running": process_running(pid),
        "tables": tables,
        "model_failure_records": failures,
    }
    STATUS_PATH.write_text(json.dumps(status, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps(status, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
