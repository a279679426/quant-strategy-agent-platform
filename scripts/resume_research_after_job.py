"""Wait for the existing run, then resume its unchanged experimental protocol."""
import argparse
import fcntl
import json
import subprocess
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "docs/strategy-research-experiments"
JOBCTL = Path.home() / ".codex/skills/background-job-runner/scripts/jobctl.py"


def progress(stage, **details):
    path = OUT / "resume_progress.json"
    temporary = path.with_suffix(".tmp")
    temporary.write_text(json.dumps({"stage": stage, **details}, ensure_ascii=False), encoding="utf-8")
    temporary.replace(path)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--previous-job", required=True)
    args = parser.parse_args()
    OUT.mkdir(parents=True, exist_ok=True)
    with (OUT / "resume.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        deadline = time.monotonic() + 24000
        progress("waiting_for_previous_run", previous_job=args.previous_job)
        print("Waiting for the previous run; no duplicate model calls will be started.", flush=True)
        while True:
            result = subprocess.run([sys.executable, str(JOBCTL), "status", args.previous_job],
                                    check=True, capture_output=True, text=True, timeout=30)
            status = json.loads(result.stdout)
            if status["status"] not in {"queued", "running"} and not status.get("process_alive"):
                break
            if time.monotonic() > deadline:
                progress("waiting_timeout")
                raise SystemExit(3)
            time.sleep(30)
        summary = OUT / "summary.json"
        if summary.exists() and json.loads(summary.read_text()).get("complete"):
            progress("completed", message="Previous run already completed all tasks")
            return
        import requests
        import run_hs300_formal_experiments as core
        core.configure_strict_model()
        response = requests.get(core.research_llm.base_url.rstrip("/") + "/user/balance",
                                headers={"Authorization": "Bearer " + core.research_llm.api_key},
                                timeout=(10, 20))
        response.raise_for_status()
        if not response.json().get("is_available"):
            progress("blocked_balance", message="Balance unavailable; no model batch started")
            raise SystemExit(4)
        progress("resuming", previous_job=args.previous_job)
        print("Resuming unchanged protocol; completed selections and matching calls are reused.", flush=True)
        result = subprocess.run([sys.executable, str(ROOT / "scripts/run_research_completion.py"),
                                 "--workers", "3", "--repeats", "3"], cwd=ROOT, timeout=21600)
        complete = summary.exists() and json.loads(summary.read_text()).get("complete", False)
        success = result.returncode == 0 and complete
        progress("completed" if success else "needs_attention", exit_code=result.returncode)
        raise SystemExit(0 if success else result.returncode or 2)


if __name__ == "__main__":
    main()
