import yaml

from rumor_tracer.paths import CONFIGS


def load(name: str) -> dict:
    """load("labels") -> configs/labels.yaml; load("models/deberta_ft") also works."""
    with open(CONFIGS / f"{name}.yaml", encoding="utf-8") as f:
        return yaml.safe_load(f)
