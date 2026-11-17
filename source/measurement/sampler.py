"""Próbnik zasobów: RAM / CPU / GPU / I/O drzewa procesów eksperymentu.

Domyślnie działa jako **osobny proces** (``_sampler_main.py``), dzięki czemu:

* próbki są pobierane regularnie, nawet gdy proces eksperymentu trzyma GIL
  w długiej operacji C (pandas, numpy),
* koszt próbkowania nie jest doliczany do CPU / RAM eksperymentu.

Awaryjnie może działać jako wątek w procesie eksperymentu (``mode="thread"``).

Każda próbka jest od razu dopisywana do pliku CSV (odporność na awarię /
przerwanie eksperymentu), a statystyki (liczba, suma, maksimum) są liczone
przyrostowo dla: całego eksperymentu, każdej linii kodu (``loc``) i każdego
jawnego etapu (``stage``) — pamięć próbnika nie rośnie z czasem trwania.
"""
from __future__ import annotations

import csv
import os
import sys
import time

import psutil

from ._shared import (PHASE_BASELINE, PHASE_END, PHASE_RUN, SLOT_LOC, SLOT_PHASE,
                      SLOT_READY, SLOT_SAMPLES, SLOT_STAGE, SLOT_STOP)
from .gpu import GPU_FIELDS, create_gpu_backend

RAW_FIELDS = (
    "t_abs", "phase", "loc_id", "stage_id",
    "rss", "rss_peak_interval", "private", "cpu_pct", "cpu_time_delta",
    "threads", "n_procs", "io_read_delta", "io_write_delta",
    "sys_cpu_pct", "sys_mem_used", "sys_mem_pct",
) + GPU_FIELDS

# Pola, dla których liczone są statystyki przyrostowe.
AGG_FIELDS = (
    "rss", "rss_peak_interval", "private", "cpu_pct", "cpu_time_delta",
    "io_read_delta", "io_write_delta", "sys_cpu_pct", "sys_mem_used",
) + GPU_FIELDS


def _peak_rss(proc: psutil.Process) -> int | None:
    """Szczytowe RSS procesu od jego startu (high-water mark), jeśli system je udostępnia."""
    try:
        if sys.platform == "win32":
            return int(proc.memory_info().peak_wset)
        if sys.platform.startswith("linux"):
            with open(f"/proc/{proc.pid}/status", encoding="ascii") as fh:
                for line in fh:
                    if line.startswith("VmHWM:"):
                        return int(line.split()[1]) * 1024
    except Exception:
        pass
    return None


class Agg:
    """Statystyki przyrostowe: {pole: [liczba, suma, max]}."""

    __slots__ = ("data",)

    def __init__(self):
        self.data: dict = {}

    def add(self, sample: dict) -> None:
        for f in AGG_FIELDS:
            v = sample.get(f)
            if v is None:
                continue
            s = self.data.get(f)
            if s is None:
                self.data[f] = [1, v, v]
            else:
                s[0] += 1
                s[1] += v
                if v > s[2]:
                    s[2] = v

    def to_json(self) -> dict:
        return {f: list(v) for f, v in self.data.items()}


class SamplerCore:
    def __init__(self, target_pid: int, state, interval: float, gpu: str,
                 csv_path: str | None, exclude_pids=()):
        self.target_pid = target_pid
        self.state = state
        self.interval = max(0.02, float(interval))
        self.gpu_pref = gpu
        self.csv_path = csv_path
        self.exclude = set(exclude_pids) | {os.getpid()}
        self.aggs = {"baseline": Agg(), "total": Agg(), "loc": {}, "stage": {}}
        self.proc_stats: dict[int, dict] = {}
        self.n_samples = 0
        self.max_gap = 0.0
        self.errors: list[str] = []
        self.gpu_info: dict = {}
        self.sampler_cpu_s = 0.0

    # ------------------------------------------------------------------ pętla
    def run(self) -> None:
        cpu_start = time.thread_time()
        try:
            self._root = psutil.Process(self.target_pid)
        except psutil.Error as exc:
            self.errors.append(f"brak procesu docelowego: {exc}")
            self.state[SLOT_READY] = 1
            return
        self._procs: dict = {self.target_pid: self._root}
        self._cpu_prev: dict = {}
        self._io_prev: dict = {}
        self._peak_prev = _peak_rss(self._root)
        self._t_prev = time.perf_counter()
        self._prime()
        gpu = create_gpu_backend(self.gpu_pref)
        self.gpu_info = gpu.info()
        self._gpu = gpu
        fh = writer = None
        if self.csv_path:
            fh = open(self.csv_path, "w", newline="", encoding="utf-8")
            writer = csv.writer(fh)
            writer.writerow(RAW_FIELDS)
        self.state[SLOT_READY] = 1
        try:
            next_t = time.perf_counter() + self.interval
            while True:
                if self.state[SLOT_STOP]:
                    break
                delay = next_t - time.perf_counter()
                if delay > 0:
                    time.sleep(min(delay, 0.05))  # krótkie drzemki -> szybka reakcja na STOP
                    continue
                next_t += self.interval
                if next_t < time.perf_counter():  # nie nadrabiaj zaległości
                    next_t = time.perf_counter() + self.interval
                if not self._root.is_running():
                    self.errors.append("proces eksperymentu zakończył się bez sygnału STOP")
                    break
                self._take(writer)
                if fh is not None and self.n_samples % 10 == 0:
                    fh.flush()
            if self._root.is_running():
                self._take(writer)  # próbka końcowa
        except Exception as exc:  # próbnik nigdy nie może przerwać eksperymentu
            self.errors.append(f"błąd próbnika: {exc!r}")
        finally:
            if fh is not None:
                fh.close()
            gpu.close()
            self.sampler_cpu_s = time.thread_time() - cpu_start

    def _prime(self) -> None:
        psutil.cpu_percent(None)
        for p in self._tree():
            self._read_proc(p)

    def _tree(self):
        procs = [self._root]
        try:
            procs += [c for c in self._root.children(recursive=True) if c.pid not in self.exclude]
        except psutil.Error:
            pass
        out = []
        for p in procs:  # zachowaj obiekty Process między próbkami
            out.append(self._procs.setdefault(p.pid, p))
        return out

    def _read_proc(self, p: psutil.Process):
        with p.oneshot():
            mi = p.memory_info()
            ct = p.cpu_times()
            threads = p.num_threads()
            try:
                io = p.io_counters()
                io_rw = (io.read_bytes, io.write_bytes)
            except (psutil.Error, AttributeError, NotImplementedError):
                io_rw = None
        cpu = ct.user + ct.system
        return mi, cpu, threads, io_rw

    # ---------------------------------------------------------------- próbka
    def _take(self, writer) -> None:
        now = time.perf_counter()
        dt = max(1e-9, now - self._t_prev)
        self.max_gap = max(self.max_gap, dt)
        self._t_prev = now
        phase = self.state[SLOT_PHASE]
        loc_id = self.state[SLOT_LOC]
        stage_id = self.state[SLOT_STAGE]

        rss = private = threads = root_rss = 0
        cpu_delta = io_r = io_w = 0.0
        pids = []
        seen = set()
        per_proc_now: dict[int, tuple] = {}
        for p in self._tree():
            try:
                mi, cpu, thr, io_rw = self._read_proc(p)
            except psutil.Error:
                continue
            pid = p.pid
            seen.add(pid)
            pids.append(pid)
            rss += mi.rss
            if pid == self.target_pid:
                root_rss = mi.rss
            priv = getattr(mi, "private", 0) or getattr(mi, "vms", 0)
            private += priv
            threads += thr
            prev = self._cpu_prev.get(pid)
            p_cpu_delta = max(0.0, cpu - prev) if prev is not None else (0.0 if pid == self.target_pid else cpu)
            cpu_delta += p_cpu_delta
            self._cpu_prev[pid] = cpu
            p_io_r = p_io_w = 0
            if io_rw is not None:
                pr = self._io_prev.get(pid)
                if pr is not None:
                    p_io_r = max(0, io_rw[0] - pr[0])
                    p_io_w = max(0, io_rw[1] - pr[1])
                    io_r += p_io_r
                    io_w += p_io_w
                self._io_prev[pid] = io_rw
            per_proc_now[pid] = (p, mi.rss, priv, p_cpu_delta, thr, p_io_r, p_io_w)
        for pid in list(self._procs):  # sprzątanie zakończonych procesów potomnych
            if pid not in seen and pid != self.target_pid:
                self._procs.pop(pid, None)
                self._cpu_prev.pop(pid, None)
                self._io_prev.pop(pid, None)

        # Szczyt RSS w przedziale: jeśli high-water mark procesu wzrósł od
        # poprzedniej próbki, to w tym przedziale wystąpił nowy szczyt o
        # dokładnie tej wartości (nawet jeśli próbka go "przegapiła").
        peak_interval = rss
        peak = _peak_rss(self._root)
        if peak is not None:
            if self._peak_prev is not None and peak > self._peak_prev:
                # szczyt dotyczy procesu głównego; procesy potomne doliczamy z próbki
                peak_interval = max(rss, peak + (rss - root_rss))
            self._peak_prev = peak

        vm = psutil.virtual_memory()
        sample = {
            "t_abs": now, "phase": phase, "loc_id": loc_id, "stage_id": stage_id,
            "rss": rss, "rss_peak_interval": peak_interval, "private": private,
            "cpu_pct": 100.0 * cpu_delta / dt, "cpu_time_delta": cpu_delta,
            "threads": threads, "n_procs": len(pids),
            "io_read_delta": io_r, "io_write_delta": io_w,
            "sys_cpu_pct": psutil.cpu_percent(None),
            "sys_mem_used": vm.total - vm.available, "sys_mem_pct": vm.percent,
        }
        gpu_per_pid = {}
        try:
            g_sample = self._gpu.sample(pids)
            gpu_per_pid = g_sample.pop("per_pid", None) or {}
            sample.update(g_sample)
        except Exception as exc:
            if len(self.errors) < 20:
                self.errors.append(f"GPU: {exc!r}")

        if phase == PHASE_BASELINE:
            self.aggs["baseline"].add(sample)
        elif phase in (PHASE_RUN, PHASE_END):
            self.aggs["total"].add(sample)
            self.aggs["loc"].setdefault(loc_id, Agg()).add(sample)
            if stage_id:
                self.aggs["stage"].setdefault(stage_id, Agg()).add(sample)
            self._update_proc_stats(now, dt, per_proc_now, gpu_per_pid)
        if writer is not None:
            writer.writerow([sample.get(f, "") if sample.get(f) is not None else "" for f in RAW_FIELDS])
        self.n_samples += 1
        self.state[SLOT_SAMPLES] = self.n_samples

    def _update_proc_stats(self, now: float, dt: float, per_proc_now: dict, gpu_per_pid: dict) -> None:
        for pid, (p, p_rss, p_priv, p_cpu_delta, p_thr, p_io_r, p_io_w) in per_proc_now.items():
            st = self.proc_stats.get(pid)
            if st is None:
                name = "python"
                ppid = None
                cmd = ""
                try:
                    with p.oneshot():
                        name = p.name()
                        ppid = p.ppid()
                        cmdline = p.cmdline()
                        cmd = " ".join(cmdline)[:160] if cmdline else name
                except psutil.Error:
                    pass
                st = self.proc_stats[pid] = {
                    "pid": pid,
                    "ppid": ppid,
                    "name": name,
                    "cmdline": cmd,
                    "is_main": pid == self.target_pid,
                    "role": "główny (eksperyment)" if pid == self.target_pid else "potomny (worker)",
                    "first_t": now,
                    "last_t": now,
                    "n_samples": 0,
                    "cpu_s": 0.0,
                    "cpu_pct_sum": 0.0,
                    "cpu_pct_peak": 0.0,
                    "ram_sum": 0,
                    "ram_peak": 0,
                    "private_peak": 0,
                    "threads_max": 0,
                    "io_read_bytes": 0,
                    "io_write_bytes": 0,
                    "gpu_util_sum": 0.0,
                    "gpu_util_count": 0,
                    "gpu_util_peak": None,
                    "gpu_mem_dedicated_peak": None,
                    "gpu_mem_shared_peak": None,
                }
            st["last_t"] = now
            st["n_samples"] += 1
            st["cpu_s"] += p_cpu_delta
            p_cpu_pct = 100.0 * p_cpu_delta / dt
            st["cpu_pct_sum"] += p_cpu_pct
            if p_cpu_pct > st["cpu_pct_peak"]:
                st["cpu_pct_peak"] = p_cpu_pct
            st["ram_sum"] += p_rss
            hwm = _peak_rss(p) or p_rss
            if max(p_rss, hwm) > st["ram_peak"]:
                st["ram_peak"] = max(p_rss, hwm)
            if p_priv > st["private_peak"]:
                st["private_peak"] = p_priv
            if p_thr > st["threads_max"]:
                st["threads_max"] = p_thr
            st["io_read_bytes"] += p_io_r
            st["io_write_bytes"] += p_io_w
            gp = gpu_per_pid.get(pid)
            if gp:
                gu = gp.get("gpu_util_pct")
                if gu is not None:
                    st["gpu_util_sum"] += gu
                    st["gpu_util_count"] += 1
                    st["gpu_util_peak"] = gu if st["gpu_util_peak"] is None else max(st["gpu_util_peak"], gu)
                gd = gp.get("gpu_mem_dedicated")
                if gd is not None:
                    st["gpu_mem_dedicated_peak"] = (
                        gd if st["gpu_mem_dedicated_peak"] is None else max(st["gpu_mem_dedicated_peak"], gd)
                    )
                gs = gp.get("gpu_mem_shared")
                if gs is not None:
                    st["gpu_mem_shared_peak"] = (
                        gs if st["gpu_mem_shared_peak"] is None else max(st["gpu_mem_shared_peak"], gs)
                    )

    # ---------------------------------------------------------------- wynik
    def result(self) -> dict:
        return {
            "n_samples": self.n_samples,
            "interval_s": self.interval,
            "max_gap_s": self.max_gap,
            "sampler_cpu_s": self.sampler_cpu_s,
            "gpu": self.gpu_info,
            "errors": self.errors,
            "processes": list(self.proc_stats.values()),
            "aggs": {
                "baseline": self.aggs["baseline"].to_json(),
                "total": self.aggs["total"].to_json(),
                "loc": {str(k): v.to_json() for k, v in self.aggs["loc"].items()},
                "stage": {str(k): v.to_json() for k, v in self.aggs["stage"].items()},
            },
        }
