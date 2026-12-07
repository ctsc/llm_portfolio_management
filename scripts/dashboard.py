"""Local dashboard for the study: python scripts/dashboard.py [--port 8000]

Serves a broker-style UI over the data folder(s). Stdlib only; no build step.
Open http://localhost:8000 in a browser. Pass --data-dir more than once to compare
books side by side (for example the live folder and a dry-run scratch folder).
"""

from __future__ import annotations

import sys
from pathlib import Path

# Allow `python scripts/dashboard.py` without installing scripts as a package.
_SCRIPTS = Path(__file__).resolve().parent
if str(_SCRIPTS) not in sys.path:
    sys.path.insert(0, str(_SCRIPTS))

from dashboard_app.server import main  # noqa: E402


if __name__ == "__main__":
    raise SystemExit(main())
