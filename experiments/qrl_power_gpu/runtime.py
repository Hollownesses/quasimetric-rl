"""Bundle-only path adapter. The builder validates the git revision and source files."""
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[2]
RAW = ROOT
UPSTREAM = ROOT / 'vendor'


def prepare():
    sys.path[:0] = [str(UPSTREAM), str(UPSTREAM / 'impls')]
    return (ROOT / 'OFFICIAL_COMMIT').read_text().strip()
