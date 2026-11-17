"""Główny obiekt pomiaru eksperymentu oraz API jawnych etapów (``stage``)."""
from __future__ import annotations

import json
import os
import subprocess
import sys
import threading
import time
import traceback
from contextlib import ContextDecorator
from datetime import datetime
from pathlib import Path

import psutil

from ._shared import (PHASE_BASELINE, PHASE_END, PHASE_RUN, SLOT_PHASE, SLOT_READY, SLOT_STAGE,
                      SLOT_STOP, StateBuffer)

_ACTIVE: "ExperimentMonitor | None" = None
_PACKAGE_DIR = Path(__file__).resolve().parent
DEFAULT_RESULTS_DIR = _PACKAGE_DIR.parent.parent / "results" / "measurements"


def measurement_disabled() -> bool:
    return os.environ.get("MEASUREMENT_DISABLE", "").strip().lower() in ("1", "true", "yes", "tak")


def get_active_monitor() -> "ExperimentMonitor | None":
    return _ACTIVE


class stage(ContextDecorator):
    """Jawnie nazwany etap eksperymentu — menedżer kontekstu lub dekorator.

    >>> with stage("Trening XGBoost"):
    ...     model.fit(X, y)

    >>> @stage("Preprocessing")
    ... def preprocess(df): ...

    Gdy pomiar nie jest aktywny (skrypt uruchomiony zwykłym ``python``), etap
    jest pustą operacją — skrypt działa identycznie, bez narzutu. Etapy mogą
    być zagnieżdżone (nazwa wynikowa: ``rodzic/dziecko``) i powtarzane w pętli
    (czasy są sumowane, liczone są też min/max/średnia na wywołanie).
    """

    def __init__(self, name: str):
        self.name = str(name)
        self._token = None
        self._monitor = None

    def _recreate_cm(self):  # każde użycie dekoratora = świeży obiekt (rekurencja, wątki)
        return stage(self.name)

    def __enter__(self):
        mon = _ACTIVE
        if mon is not None:
            try:
                self._token = mon._enter_stage(self.name)
                self._monitor = mon
            except Exception:
                self._token = None
        return self

    def __exit__(self, exc_type, exc, tb):
        if self._token is not None and self._monitor is not None:
            try:
                self._monitor._exit_stage(self._token, failed=exc_type is not None)
            except Exception:
                pass
        self._token = self._monitor = None
        return False


class ExperimentMonitor:
    """Mierzy czas (całkowity, per sekcja/linia kodu, per jawny etap) oraz
    zużycie RAM / CPU / GPU / I/O całego drzewa procesów eksperymentu.

    Zwykle używany przez ``source/measure.py``; można też bezpośrednio::

        with ExperimentMonitor("moj_eksperyment"):
            ...
    """

    def __init__(self, name: str | None = None, *, script_path=None, script_args=None,
                 trace_code=None, trace_scope: str = "script", trace_backend: str = "auto",
                 project_dir=None, output_dir=None, run_dir=None, interval: float = 0.25,
                 gpu: str = "auto", sampler: str = "process", hot_line_limit: int = 100_000,
                 baseline_seconds: float = 1.0, plot: bool = True, verbose: bool = True,
                 extra_settings: dict | None = None):
        self.script_path = str(Path(script_path).resolve()) if script_path else None
        self.name = name or (Path(self.script_path).stem if self.script_path else "eksperyment")
        self.script_args = list(script_args or [])
        self.trace_code = trace_code
        self.trace_scope = trace_scope
        self.trace_backend = trace_backend
        self.project_dir = project_dir or (str(Path(self.script_path).parent) if self.script_path else None)
        self.output_dir = Path(output_dir) if output_dir else DEFAULT_RESULTS_DIR
        self.run_dir = Path(run_dir) if run_dir else None
        self.interval = interval
        self.gpu = gpu
        self.sampler_mode = sampler
        self.hot_line_limit = hot_line_limit
        self.baseline_seconds = max(0.0, baseline_seconds)
        self.plot = plot
        self.verbose = verbose
        self.extra_settings = extra_settings or {}

        self.notes: list[str] = []
        self.tracer = None
        self.result: dict | None = None
        self._started = self._stopped = False
        self._tls = threading.local()
        self._stage_ids: dict = {}
        self._stage_paths: list = [None]
        self._stage_stats: dict = {}
        self._stage_events: list = []
        self._main_ident = None
        self._proc = psutil.Process()
        self._sampler_proc = None
        self._sampler_thread = None
        self._sampler_core = None
        self._status = "ok"
        self._exit_code = 0
        self._error = None

    # ================================================================ start
    def start(self, frame_to_patch=None) -> "ExperimentMonitor":
        global _ACTIVE
        if _ACTIVE is not None:
            raise RuntimeError("Inny pomiar (ExperimentMonitor) jest już aktywny w tym procesie.")
        self._main_ident = threading.get_ident()
        self.started_at = datetime.now().astimezone()
        if self.run_dir is None:
            stamp = self.started_at.strftime("%Y%m%d-%H%M%S")
            self.run_dir = self.output_dir / self.name / stamp
        self.run_dir.mkdir(parents=True, exist_ok=True)
        self.raw_csv = self.run_dir / "timeseries_raw.csv"

        self._start_sampler()

        if self.baseline_seconds > 0:  # stan komputera przed eksperymentem
            self._state[SLOT_PHASE] = PHASE_BASELINE
            time.sleep(self.baseline_seconds)

        if self.trace_code is not None:
            from .tracer import ScriptTracer

            self.tracer = ScriptTracer(self._state, root_code=self.trace_code, scope=self.trace_scope,
                                       project_dir=self.project_dir, backend=self.trace_backend,
                                       hot_line_limit=self.hot_line_limit)
        self.t0 = time.perf_counter()
        self.cpu0 = time.process_time()
        self._state[SLOT_PHASE] = PHASE_RUN
        if self.tracer is not None:
            self.tracer.start(frame_to_patch=frame_to_patch)
            self.notes.extend(self.tracer.notes)
        _ACTIVE = self
        self._started = True
        return self

    def _start_sampler(self) -> None:
        mode = self.sampler_mode
        if mode == "process":
            try:
                self._state = StateBuffer.create_shared()
                self._result_json = self.run_dir / "sampler_result.json"
                cfg = {"shm_name": self._state.name, "target_pid": os.getpid(),
                       "interval": self.interval, "gpu": self.gpu, "csv_path": str(self.raw_csv),
                       "result_path": str(self._result_json)}
                log = open(self.run_dir / "sampler.log", "w", encoding="utf-8")
                self._sampler_proc = subprocess.Popen(
                    [sys.executable, str(_PACKAGE_DIR / "_sampler_main.py"), json.dumps(cfg)],
                    stdin=subprocess.DEVNULL, stdout=log, stderr=log)
                log.close()
                deadline = time.perf_counter() + 30
                while not self._state[SLOT_READY]:
                    if self._sampler_proc.poll() is not None or time.perf_counter() > deadline:
                        raise RuntimeError("proces próbnika nie wystartował (szczegóły: sampler.log)")
                    time.sleep(0.02)
                return
            except Exception as exc:
                self.notes.append(f"Próbnik jako osobny proces niedostępny ({exc}); użyto wątku.")
                if self._sampler_proc is not None and self._sampler_proc.poll() is None:
                    self._sampler_proc.kill()
                self._sampler_proc = None
                try:
                    self._state.close()
                except Exception:
                    pass
        # tryb wątkowy
        from .sampler import SamplerCore

        self.sampler_mode = "thread"
        self._state = StateBuffer.create_local()
        self._sampler_core = SamplerCore(os.getpid(), self._state, self.interval, self.gpu, str(self.raw_csv))
        self._sampler_thread = threading.Thread(target=self._sampler_core.run, name="measurement-sampler",
                                                daemon=True)
        self._sampler_thread.start()
        deadline = time.perf_counter() + 30
        while not self._state[SLOT_READY] and time.perf_counter() < deadline:
            time.sleep(0.01)

    # ================================================================ etapy
    def _stack(self) -> list:
        st = getattr(self._tls, "stack", None)
        if st is None:
            st = self._tls.stack = []
        return st

    def _stage_id(self, path: str) -> int:
        sid = self._stage_ids.get(path)
        if sid is None:
            sid = self._stage_ids[path] = len(self._stage_paths)
            self._stage_paths.append(path)
        return sid

    def _enter_stage(self, name: str):
        stack = self._stack()
        stack.append(name)
        path = "/".join(stack)
        sid = self._stage_id(path)
        is_main = threading.get_ident() == self._main_ident
        if is_main:
            self._state[SLOT_STAGE] = sid
        rss = self._proc.memory_info().rss
        return (path, sid, len(stack), is_main, time.perf_counter(), time.process_time(), rss)

    def _exit_stage(self, token, failed: bool) -> None:
        path, sid, depth, is_main, t_start, c_start, rss_start = token
        t_end = time.perf_counter()
        c_end = time.process_time()
        rss_end = self._proc.memory_info().rss
        stack = self._stack()
        del stack[depth - 1:]
        if is_main:
            self._state[SLOT_STAGE] = self._stage_id("/".join(stack)) if stack else 0
        wall = t_end - t_start
        st = self._stage_stats.get(path)
        if st is None:
            st = self._stage_stats[path] = {"id": sid, "count": 0, "failed": 0, "wall_s": 0.0,
                                            "wall_min_s": float("inf"), "wall_max_s": 0.0,
                                            "cpu_s": 0.0, "rss_delta_max": None, "main_thread": is_main}
        st["count"] += 1
        st["failed"] += int(failed)
        st["wall_s"] += wall
        st["wall_min_s"] = min(st["wall_min_s"], wall)
        st["wall_max_s"] = max(st["wall_max_s"], wall)
        if is_main:  # process_time obejmuje wszystkie wątki procesu
            st["cpu_s"] += c_end - c_start
        delta = rss_end - rss_start
        st["rss_delta_max"] = delta if st["rss_delta_max"] is None else max(st["rss_delta_max"], delta)
        if len(self._stage_events) < 20_000:
            self._stage_events.append((t_start, t_end, path))

    def stage(self, name: str) -> stage:
        return stage(name)

    # ================================================================ stop
    def set_outcome(self, status: str, exit_code: int = 0, error: str | None = None) -> None:
        self._status, self._exit_code, self._error = status, exit_code, error

    def stop(self) -> dict | None:
        global _ACTIVE
        if not self._started or self._stopped:
            return self.result
        self._stopped = True
        t_end = time.perf_counter()
        cpu_end = time.process_time()
        if self.tracer is not None:
            self.tracer.stop()
        self.finished_at = datetime.now().astimezone()
        _ACTIVE = None

        self._state[SLOT_PHASE] = PHASE_END
        self._state[SLOT_STOP] = 1
        sampler_result = self._collect_sampler()
        self._state.close()

        from .environment import collect_environment, file_sha256
        from .report import build_result, write_outputs

        exact_peak = None
        try:
            mi = self._proc.memory_info()
            exact_peak = getattr(mi, "peak_wset", None)
            if exact_peak is None:
                import resource

                ru = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
                exact_peak = ru if sys.platform == "darwin" else ru * 1024
        except Exception:
            pass

        meta = {
            "name": self.name,
            "script": self.script_path,
            "script_sha256": file_sha256(self.script_path) if self.script_path else None,
            "args": self.script_args,
            "cwd": os.getcwd(),
            "started_at": self.started_at.isoformat(timespec="seconds"),
            "finished_at": self.finished_at.isoformat(timespec="seconds"),
            "status": self._status,
            "exit_code": self._exit_code,
            "error": self._error,
        }
        settings = {
            "sampling_interval_s": self.interval,
            "sampler_mode": self.sampler_mode,
            "gpu_preference": self.gpu,
            "trace_backend": self.tracer.backend if self.tracer else "off",
            "trace_scope": self.trace_scope if self.tracer else None,
            "hot_line_limit": self.hot_line_limit,
            "baseline_s": self.baseline_seconds,
            **self.extra_settings,
        }
        try:
            env = collect_environment(self.script_path, sampler_result.get("gpu"))
        except Exception as exc:
            env = {"error": repr(exc)}
        try:
            self.result = build_result(
                meta=meta, settings=settings, env=env, t0=self.t0, t_end=t_end,
                cpu_s=cpu_end - self.cpu0, exact_peak_rss=exact_peak, tracer=self.tracer,
                sampler=sampler_result, stage_stats=self._stage_stats, stage_paths=self._stage_paths,
                stage_events=self._stage_events, notes=self.notes)
            write_outputs(self.result, self.run_dir, raw_csv=self.raw_csv, t0=self.t0,
                          tracer=self.tracer, stage_paths=self._stage_paths,
                          stage_events=self._stage_events, plot=self.plot)
        except Exception:
            err = traceback.format_exc()
            (self.run_dir / "measurement_error.log").write_text(err, encoding="utf-8")
            print(f"[pomiar] Błąd podczas tworzenia raportu — szczegóły w {self.run_dir}", file=sys.stderr)
            print(err, file=sys.stderr)
            return self.result
        if self.verbose:
            from .report import print_console_summary

            print_console_summary(self.result, self.run_dir)
        return self.result

    def _collect_sampler(self) -> dict:
        if self._sampler_proc is not None:
            try:
                self._sampler_proc.wait(timeout=30)
            except subprocess.TimeoutExpired:
                self._sampler_proc.kill()
                self.notes.append("Próbnik nie zakończył się w czasie — zatrzymano go siłą.")
            try:
                data = json.loads(self._result_json.read_text(encoding="utf-8"))
                self._result_json.unlink()
                return data
            except Exception as exc:
                self.notes.append(f"Brak wyników próbnika ({exc}).")
                return {}
        if self._sampler_thread is not None:
            self._sampler_thread.join(timeout=30)
            return self._sampler_core.result()
        return {}

    # ================================================================ with
    def __enter__(self):
        if not self._started:
            self.start()
        return self

    def __exit__(self, exc_type, exc, tb):
        if exc_type is not None and self._status == "ok":
            if issubclass(exc_type, KeyboardInterrupt):
                self.set_outcome("interrupted", 130)
            elif issubclass(exc_type, SystemExit):
                code = exc.code if isinstance(exc.code, int) else (0 if exc.code is None else 1)
                self.set_outcome("ok" if code == 0 else "error", code)
            else:
                self.set_outcome("error", 1, "".join(traceback.format_exception(exc_type, exc, tb)))
        self.stop()
        return False
