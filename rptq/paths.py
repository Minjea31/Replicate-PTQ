"""Project paths, with optional overrides for large external files."""

import os
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
CACHE = Path(os.environ.get("RPTQ_CACHE", ROOT / ".cache")).expanduser()
ASSETS = Path(os.environ.get("RPTQ_CHECKPOINTS", CACHE / "checkpoints")).expanduser()
