from pathlib import Path

import yaml


PROJECT_ROOT = Path(__file__).resolve().parents[1]


def load_config() -> dict:
    config_path = PROJECT_ROOT / "configs" / "configuration.yaml"
    with config_path.open(encoding="utf-8") as file:
        return yaml.safe_load(file)
