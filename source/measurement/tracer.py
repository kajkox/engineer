"""Śledzenie czasu wykonania linii i sekcji kodu (sys.monitoring / sys.settrace)."""
from __future__ import annotations

import os
from pathlib import Path
import sys
import threading
import time

from ._shared import SLOT_LOC
from .sections import Section, SectionMap

TOOL_NAME = "experiment-measurement"
_PACKAGE_DIR = os.path.normcase(str(Path(__file__).resolve().parent))


def iter_code_objects(code):
    stack = [code]
    while stack:
        co = stack.pop()
        yield co
        stack.extend(c for c in co.co_consts if hasattr(c, "co_code"))


class ScriptTracer:
    def __init__(
        self,
        state,
        root_code=None,
        scope: str = "script",
        project_dir=None,
        backend: str = "auto",
        hot_line_limit: int = 100_000,
        timeline_cap: int = 50_000,
    ):
        self.state = state
        self.root_code = root_code
        self.scope = scope
        self.project_dir = (
            os.path.normcase(str(Path(project_dir).resolve())) if project_dir else None
        )
        self.hot_line_limit = max(1, int(hot_line_limit))
        self.timeline_cap = timeline_cap
        self.backend = backend
        self.notes: list[str] = []

        self.loc_keys: list = [None]
        self.loc_hits: list = [0]
        self.loc_wall: list = [0.0]
        self.loc_cpu: list = [0.0]
        self.loc_section: list = [0]
        self.sections: list = [None]
        self.section_entries: list = [0]
        self.transitions: list = []
        self.disabled_hot: set = set()
        self.callback_errors = 0

        self._section_maps: dict = {}
        self._section_gsid: dict = {}
        self._code_lines: dict = {}
        self._file_ok: dict = {}
        self._script_file = root_code.co_filename if root_code is not None else None
        self._cur = 0
        self._cur_sec = 0
        self._t = self._c = 0.0
        self._tool = None
        self._codes: list = []
        self._view = state.view
        self.active = False

    def _traced_file(self, filename: str) -> bool:
        ok = self._file_ok.get(filename)
        if ok is None:
            if filename == self._script_file:
                ok = True
            elif self.scope == "project" and self.project_dir and not filename.startswith("<"):
                try:
                    norm = os.path.normcase(str(Path(filename).resolve()))
                    ok = (
                        norm.startswith(self.project_dir + os.sep)
                        and f"{os.sep}site-packages{os.sep}" not in norm
                        and not norm.startswith(_PACKAGE_DIR + os.sep)
                    )
                except OSError:
                    ok = False
            else:
                ok = False
            self._file_ok[filename] = ok
        return ok

    def _new_loc(self, filename: str, line: int) -> int:
        smap = self._section_maps.get(filename)
        if smap is None:
            smap = self._section_maps[filename] = SectionMap.from_file(filename)
        sec: Section = smap.section_for_line(line)
        gkey = (filename, sec.index)
        gsid = self._section_gsid.get(gkey)
        if gsid is None:
            gsid = self._section_gsid[gkey] = len(self.sections)
            self.sections.append((filename, sec))
            self.section_entries.append(0)
        lid = len(self.loc_keys)
        self.loc_keys.append((filename, line))
        self.loc_hits.append(0)
        self.loc_wall.append(0.0)
        self.loc_cpu.append(0.0)
        self.loc_section.append(gsid)
        return lid

    def _record(self, code, line, frame_getter):
        now = time.perf_counter()
        cpu = time.process_time()
        cur = self._cur
        self.loc_wall[cur] += now - self._t
        self.loc_cpu[cur] += cpu - self._c
        self._t = now
        self._c = cpu

        lines = self._code_lines.get(code)
        if lines is None:
            lines = self._code_lines[code] = {}
        lid = lines.get(line)
        if lid is None:
            lid = lines[line] = self._new_loc(code.co_filename, line)
        hits = self.loc_hits[lid] + 1
        self.loc_hits[lid] = hits
        self._cur = lid
        self._view[SLOT_LOC] = lid
        gsid = self.loc_section[lid]
        if gsid != self._cur_sec:
            self._cur_sec = gsid
            self.section_entries[gsid] += 1
            if len(self.transitions) < self.timeline_cap:
                self.transitions.append((now, gsid))
        if hits >= self.hot_line_limit:
            self._handle_hot(code, lid, frame_getter)
            return True
        return False

    def _handle_hot(self, code, lid, frame_getter) -> None:
        self.disabled_hot.add(lid)
        if code.co_name == "<module>":
            return
        try:
            f = frame_getter() if frame_getter is not None else sys._getframe()
            while f is not None and f.f_code is not code:
                f = f.f_back
            f = f.f_back if f is not None else None
            while f is not None:
                if f.f_code is not code and self._traced_file(f.f_code.co_filename):
                    lines = self._code_lines.setdefault(f.f_code, {})
                    caller = lines.get(f.f_lineno)
                    if caller is None:
                        caller = lines[f.f_lineno] = self._new_loc(
                            f.f_code.co_filename, f.f_lineno
                        )
                    self._cur = caller
                    self._view[SLOT_LOC] = caller
                    return
                f = f.f_back
        except Exception:
            pass

    def _on_line_monitoring(self, code, line):
        if self.scope == "project" and not self._traced_file(code.co_filename):
            return sys.monitoring.DISABLE
        if threading.get_ident() != self._main_ident:
            return None
        try:
            if self._record(code, line, None):
                return sys.monitoring.DISABLE
        except Exception:
            self.callback_errors += 1
        return None

    def _start_monitoring(self) -> None:
        mon = sys.monitoring
        for tid in (4, 3, mon.PROFILER_ID, mon.OPTIMIZER_ID):
            if mon.get_tool(tid) is None:
                mon.use_tool_id(tid, TOOL_NAME)
                self._tool = tid
                break
        else:
            raise RuntimeError("brak wolnego identyfikatora sys.monitoring")
        mon.register_callback(self._tool, mon.events.LINE, self._on_line_monitoring)
        if self.scope == "project":
            mon.set_events(self._tool, mon.events.LINE)
        elif self.root_code is not None:
            for co in iter_code_objects(self.root_code):
                mon.set_local_events(self._tool, co, mon.events.LINE)
                self._codes.append(co)

    def _stop_monitoring(self) -> None:
        mon = sys.monitoring
        if self._tool is None:
            return
        try:
            mon.set_events(self._tool, 0)
            for co in self._codes:
                mon.set_local_events(self._tool, co, 0)
            mon.register_callback(self._tool, mon.events.LINE, None)
        finally:
            mon.free_tool_id(self._tool)
            self._tool = None

    def _global_trace(self, frame, event, arg):
        if event != "call":
            return None
        code = frame.f_code
        if code in self._hot_codes or not self._traced_file(code.co_filename):
            return None
        return self._local_trace

    def _local_trace(self, frame, event, arg):
        if event == "line":
            try:
                if (
                    self._record(frame.f_code, frame.f_lineno, lambda: frame)
                    and frame.f_code.co_name != "<module>"
                ):
                    self._hot_codes.add(frame.f_code)
                    frame.f_trace_lines = False
            except Exception:
                self.callback_errors += 1
        return self._local_trace

    def start(self, frame_to_patch=None) -> None:
        self._main_ident = threading.get_ident()
        self._t = time.perf_counter()
        self._c = time.process_time()
        backend = self.backend
        if backend == "auto":
            backend = "monitoring" if hasattr(sys, "monitoring") else "settrace"
        if backend == "monitoring":
            try:
                self._start_monitoring()
            except Exception as exc:
                self.notes.append(f"sys.monitoring niedostępne ({exc}) - użyto settrace")
                backend = "settrace"
        if backend == "settrace":
            self._hot_codes = set()
            if sys.gettrace() is not None:
                self.notes.append("wykryto aktywny debugger - śledzenie linii wyłączone")
                backend = "off"
            else:
                sys.settrace(self._global_trace)
                f = frame_to_patch
                while f is not None:
                    if self._traced_file(f.f_code.co_filename):
                        f.f_trace = self._local_trace
                    f = f.f_back
        self.backend = backend
        self.active = backend in ("monitoring", "settrace")

    def stop(self) -> None:
        if not self.active:
            return
        self.active = False
        if self.backend == "monitoring":
            self._stop_monitoring()
        elif self.backend == "settrace":
            sys.settrace(None)
            f = sys._getframe()
            while f is not None:
                f.f_trace = None
                f = f.f_back
        now = time.perf_counter()
        self.loc_wall[self._cur] += now - self._t
        self.loc_cpu[self._cur] += time.process_time() - self._c
        self._view = None

    def section_maps(self) -> dict:
        return self._section_maps
