"""Shared test setup: make the repository's script folders importable."""
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
for sub in ("code", "tools", "demo/live", "demo/video"):
    p = str(ROOT / sub)
    if p not in sys.path:
        sys.path.insert(0, p)
