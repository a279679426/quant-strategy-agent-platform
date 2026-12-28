from __future__ import annotations

from pathlib import Path

import yaml


class StrategyCatalog:
    def __init__(self, yaml_file: Path):
        self.yaml_file = yaml_file
        with yaml_file.open("r", encoding="utf-8") as fp:
            payload = yaml.safe_load(fp) or {}
        self.templates = payload.get("templates", [])

    def list_templates(self) -> list[dict]:
        return self.templates

    def get(self, strategy_id: str) -> dict:
        for template in self.templates:
            if template["id"] == strategy_id:
                return template
        raise KeyError(f"Unknown strategy template: {strategy_id}")

