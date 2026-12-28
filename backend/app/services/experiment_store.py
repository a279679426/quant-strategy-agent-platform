from __future__ import annotations

import json
from datetime import datetime
from pathlib import Path
from uuid import uuid4

from app.core.config import settings


class ExperimentStore:
    def __init__(self):
        self.base_dir = Path(settings.experiment_dir)
        self.base_dir.mkdir(parents=True, exist_ok=True)

    def save(self, payload: dict) -> str:
        experiment_id = str(uuid4())
        created_at = datetime.now().isoformat(timespec="seconds")
        record = {"experiment_id": experiment_id, "created_at": created_at, **payload}
        target = self.base_dir / f"{created_at[:10]}_{experiment_id}.json"
        target.write_text(json.dumps(record, ensure_ascii=False, indent=2), encoding="utf-8")
        return experiment_id

    def recent(self, limit: int = 10) -> list[dict]:
        records = []
        for path in sorted(self.base_dir.glob("*.json"), reverse=True)[:limit]:
            try:
                records.append(json.loads(path.read_text(encoding="utf-8")))
            except Exception:
                continue
        return records
