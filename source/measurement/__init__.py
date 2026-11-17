"""Pakiet pomiaru eksperymentów (czas wykonania, procesy, RAM, CPU, GPU, I/O).

Najczęstsze sposoby użycia:

1. Bez żadnych zmian w kodzie skryptu (zalecane):
   ``python source/measure.py source/01_baseline_and_global_xai.py``
   ``python source/measure.py 01 02 03``
   ``python source/measure.py --all``

2. Jedna linijka na początku skryptu eksperymentu:
   ``import measurement.auto``

3. Jawny menedżer kontekstu / oznaczenie własnych etapów w kodzie:
   ``from measurement import ExperimentMonitor, stage``
"""
from __future__ import annotations

from .monitor import (
    DEFAULT_RESULTS_DIR,
    ExperimentMonitor,
    get_active_monitor,
    measurement_disabled,
    stage,
)
from .runner import compare_runs, discover_scripts, main, resolve_script, run_script

__all__ = [
    "DEFAULT_RESULTS_DIR",
    "ExperimentMonitor",
    "compare_runs",
    "discover_scripts",
    "get_active_monitor",
    "main",
    "measurement_disabled",
    "resolve_script",
    "run_script",
    "stage",
]
