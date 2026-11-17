"""Główny skrypt uruchomieniowy pomiarów eksperymentów.

Przykłady użycia:
  python source/measure.py 01
  python source/measure.py source/03_kfold_statistical_evaluation.py
  python source/measure.py 01 02 03
  python source/measure.py --all
  python source/measure.py --compare
"""
from __future__ import annotations

import sys
from pathlib import Path

_THIS_DIR = Path(__file__).resolve().parent
if str(_THIS_DIR) not in sys.path:
    sys.path.insert(0, str(_THIS_DIR))

from measurement.runner import main  # noqa: E402

if __name__ == "__main__":
    sys.exit(main())
