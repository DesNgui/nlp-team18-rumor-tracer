"""All repo paths in one place. Import these instead of hard-coding strings."""
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
CONFIGS = ROOT / "configs"
PROMPTS = ROOT / "prompts"
DATA = ROOT / "data"
LEGACY_DATA = ROOT / "archive" / "initial-data-scaffold"
SEEDS = LEGACY_DATA / "seeds"
RETELLINGS = LEGACY_DATA / "retellings"
CHAINS = LEGACY_DATA / "chains"
CLAIMS = DATA / "claims"
ANNOTATIONS = LEGACY_DATA / "annotations"
SPLITS = DATA / "splits"
RUNS = ROOT / "runs"

SEEDS_RAW = SEEDS / "01_seeds_proposed.csv"
SEEDS_CSV = SEEDS / "seeds.csv"
CHAINS_CSV = CHAINS / "chains.csv"
MESSAGES_CSV = CHAINS / "messages.csv"
SPLIT_JSON = SPLITS / "family_splits.json"
TEST_LOG = RUNS / "TEST_LOG.md"
