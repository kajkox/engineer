"""Automatyczne włączenie pomiaru po zaimportowaniu modułu:

    import measurement.auto

Jeśli skrypt został już uruchomiony przez ``source/measure.py`` (lub zmienna
środowiskowa ``MEASUREMENT_DISABLE=1`` jest ustawiona), import jest bezpieczną
pustą operacją — nie tworzy podwójnego monitora.
"""
from __future__ import annotations

import atexit
import os
import sys
import traceback
from pathlib import Path

from .monitor import ExperimentMonitor, get_active_monitor, measurement_disabled


def _find_main_frame():
    """Znajduje ramkę wykonywania głównego skryptu (__main__)."""
    f = sys._getframe()
    main_frame = None
    while f is not None:
        if f.f_globals.get("__name__") == "__main__":
            main_frame = f
        f = f.f_back
    return main_frame


def _activate_auto() -> ExperimentMonitor | None:
    if measurement_disabled() or get_active_monitor() is not None:
        return None
    frame = _find_main_frame()
    if frame is None:
        return None
    script_file = frame.f_code.co_filename
    if not script_file or script_file.startswith("<"):
        return None
    script_path = Path(script_file).resolve()
    interval = float(os.environ.get("MEASUREMENT_INTERVAL", "0.25"))
    gpu = os.environ.get("MEASUREMENT_GPU", "auto")
    scope = os.environ.get("MEASUREMENT_SCOPE", "script")

    mon = ExperimentMonitor(
        name=script_path.stem,
        script_path=script_path,
        script_args=sys.argv[1:],
        trace_code=frame.f_code,
        trace_scope=scope,
        interval=interval,
        gpu=gpu,
    )
    mon.start(frame_to_patch=frame)

    prev_excepthook = sys.excepthook

    def _excepthook(exc_type, exc, tb):
        if issubclass(exc_type, KeyboardInterrupt):
            mon.set_outcome("interrupted", 130)
        else:
            mon.set_outcome("error", 1, "".join(traceback.format_exception(exc_type, exc, tb)))
        mon.stop()
        prev_excepthook(exc_type, exc, tb)

    sys.excepthook = _excepthook
    atexit.register(mon.stop)
    return mon


monitor = _activate_auto()
