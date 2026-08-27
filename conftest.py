"""Make the packaged `model_project` and its `scripts` subpackage importable
when running the test suite, so authors and reviewers do not need to set
`PYTHONPATH=model_project` manually.
"""

from __future__ import annotations

import sys
from pathlib import Path

_REPO_ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(_REPO_ROOT / "model_project"))
