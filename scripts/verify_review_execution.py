"""Live-model integration check using archived backtest evidence, not a new return experiment."""
import json
from datetime import datetime, timezone
from pathlib import Path

import run_hs300_formal_experiments as experiment


def main():
    root = Path(__file__).resolve().parents[1]
    source = root / "docs/hs300-formal-experiments/raw/formal_momentum.json"
    record = json.loads(source.read_text(encoding="utf-8"))
    output_dir = root / "docs/hs300-formal-experiments/review-execution-verification"
    output_dir.mkdir(parents=True, exist_ok=True)
    experiment.RAW_DIR = output_dir
    experiment.configure_strict_model()
    candidates = [experiment.CandidateResult(**item) for item in record["candidate_results"]
                  if item["round_id"] == 1]
    if not candidates:
        raise ValueError("No archived first-round candidate evidence")
    review = experiment.review_round(
        record["strategy_id"], record["strategy_name"], record["base_train_metrics"],
        candidates, 1, stage_prefix="live_execution_check")
    params, metrics, audit = experiment.apply_candidate_review(
        record["base_params"], record["base_train_metrics"], candidates, review)
    result = {
        "purpose": "live model integration smoke test; archived financial metrics are not recomputed",
        "checked_at_utc": datetime.now(timezone.utc).isoformat(),
        "evidence_source": str(source), "review": review,
        "execution_audit": audit, "selected_params": params,
        "archived_selected_metrics": metrics,
    }
    (output_dir / "result.json").write_text(json.dumps(result, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps({"decision": review["decision"], "applied": audit["applied"],
                      "reason": audit["reason"], "result": str(output_dir / "result.json")}, ensure_ascii=False))


if __name__ == "__main__":
    main()
