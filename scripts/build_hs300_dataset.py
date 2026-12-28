from __future__ import annotations

import json
import os
import sys
from pathlib import Path


PROJECT_ROOT = Path(__file__).resolve().parents[1]
BACKEND_ROOT = PROJECT_ROOT / "backend"
if str(BACKEND_ROOT) not in sys.path:
    sys.path.insert(0, str(BACKEND_ROOT))

from app.services.hs300_dataset import HS300DatasetBuilder  # noqa: E402


def main() -> None:
    start_date = os.getenv("HS300_START_DATE", "2024-01-01")
    end_date = os.getenv("HS300_END_DATE", "2026-06-30")
    output_dir = Path(
        os.getenv(
            "HS300_DATASET_DIR",
            str(BACKEND_ROOT / "data" / "hs300_formal_2024_2026"),
        )
    )
    force = os.getenv("HS300_FORCE_DOWNLOAD", "0") == "1"
    dataset = HS300DatasetBuilder(output_dir).load_or_build(start_date, end_date, force=force)
    print(json.dumps(dataset.manifest, ensure_ascii=False, indent=2), flush=True)


if __name__ == "__main__":
    main()
