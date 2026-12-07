"""Top-level Flask entrypoint for deployments rooted at MainProject/."""

import os
import sys
from pathlib import Path

FLOOD_DIR = Path(__file__).resolve().parent / "flood_system"
if str(FLOOD_DIR) not in sys.path:
    sys.path.insert(0, str(FLOOD_DIR))
os.chdir(FLOOD_DIR)

from src.webapp.app import app  # noqa: E402, F401

if __name__ == "__main__":
    app.run(host="0.0.0.0", port=int(os.environ.get("PORT", 5000)))
