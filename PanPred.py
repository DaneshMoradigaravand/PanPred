#!/usr/bin/env python3
"""Compatibility shim for PanPred 0.1's entry point.

PanPred is now a proper package with a ``panpred`` command; this file only
forwards to it so that existing scripts and the Docker image keep working:

    python3 PanPred.py predict_GB -i curated_input_G.csv

is the same as

    panpred train --model gb --curated curated_input_G.csv

Run ``panpred --help`` for the current interface.
"""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

from panpred.cli import main  # noqa: E402

if __name__ == "__main__":
    raise SystemExit(main())
