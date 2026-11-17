"""Odczyt zużycia GPU — kilka niezależnych backendów, każdy opcjonalny.

* ``nvml``  — karty NVIDIA (biblioteka sterownika nvml.dll / libnvidia-ml.so),
  ładowana przez ctypes, więc nie wymaga dodatkowych pakietów Pythona.
* ``pdh``   — liczniki wydajności Windows (``GPU Engine``, ``GPU Process
  Memory``). Działa dla dowolnego producenta (Intel / AMD / NVIDIA) i podaje
  też zużycie *per proces* — tak samo jak Menedżer zadań.
* ``none``  — brak GPU / brak dostępu; pomiar GPU jest wtedy pomijany, a
  reszta pomiarów działa normalnie.

Tryb ``auto`` łączy wszystkie dostępne backendy (NVML ma pierwszeństwo dla
metryk całego urządzenia, PDH uzupełnia metryki procesu).
"""
from __future__ import annotations

import ctypes
import os
import re
import sys

GPU_FIELDS = (
    "gpu_util_pct",            # obciążenie GPU (całe urządzenie; max po kartach)
    "gpu_mem_used",            # zajęta pamięć dedykowana GPU [B] (suma po kartach)
    "proc_gpu_util_pct",       # obciążenie GPU przez proces eksperymentu (+ potomne)
    "proc_gpu_mem_dedicated",  # pamięć dedykowana GPU zajęta przez proces [B]
    "proc_gpu_mem_shared",     # pamięć współdzielona GPU zajęta przez proces [B]
)


class GpuBackend:
    name = "none"

    def __init__(self, reason: str = "brak obsługiwanego GPU / sterownika"):
        self.reason = reason

    def sample(self, pids) -> dict:
        return {}

    def info(self) -> dict:
        return {"backend": self.name, "reason": self.reason}

    def close(self) -> None:
        pass


# --------------------------------------------------------------------------- NVML
class _NvmlUtil(ctypes.Structure):
    _fields_ = [("gpu", ctypes.c_uint), ("memory", ctypes.c_uint)]


class _NvmlMem(ctypes.Structure):
    _fields_ = [("total", ctypes.c_ulonglong), ("free", ctypes.c_ulonglong),
                ("used", ctypes.c_ulonglong)]


class _NvmlProc(ctypes.Structure):
    _fields_ = [("pid", ctypes.c_uint), ("usedGpuMemory", ctypes.c_ulonglong),
                ("gpuInstanceId", ctypes.c_uint), ("computeInstanceId", ctypes.c_uint)]


_NVML_NOT_AVAILABLE = 0xFFFFFFFFFFFFFFFF


class NvmlBackend(GpuBackend):
    name = "nvml"

    def __init__(self):
        super().__init__("")
        self._lib = self._load()
        if self._lib.nvmlInit_v2() != 0:
            raise RuntimeError("nvmlInit nie powiodło się")
        count = ctypes.c_uint(0)
        self._lib.nvmlDeviceGetCount_v2(ctypes.byref(count))
        if count.value == 0:
            raise RuntimeError("NVML: brak urządzeń")
        self._handles = []
        self._devices = []
        for i in range(count.value):
            h = ctypes.c_void_p()
            if self._lib.nvmlDeviceGetHandleByIndex_v2(i, ctypes.byref(h)) != 0:
                continue
            name = ctypes.create_string_buffer(96)
            self._lib.nvmlDeviceGetName(h, name, 96)
            mem = _NvmlMem()
            self._lib.nvmlDeviceGetMemoryInfo(h, ctypes.byref(mem))
            self._handles.append(h)
            self._devices.append({"index": i, "name": name.value.decode(errors="replace"),
                                  "memory_total": int(mem.total)})
        drv = ctypes.create_string_buffer(80)
        self._driver = drv.value.decode() if self._lib.nvmlSystemGetDriverVersion(drv, 80) == 0 else None
        self._proc_fn = getattr(self._lib, "nvmlDeviceGetComputeRunningProcesses_v3", None)

    @staticmethod
    def _load():
        candidates = []
        if sys.platform == "win32":
            sysroot = os.environ.get("SystemRoot", r"C:\Windows")
            pf = os.environ.get("ProgramFiles", r"C:\Program Files")
            candidates = [os.path.join(sysroot, "System32", "nvml.dll"),
                          os.path.join(pf, "NVIDIA Corporation", "NVSMI", "nvml.dll"), "nvml.dll"]
        else:
            candidates = ["libnvidia-ml.so.1", "libnvidia-ml.so"]
        last = None
        for c in candidates:
            try:
                return ctypes.CDLL(c)
            except OSError as exc:
                last = exc
        raise RuntimeError(f"nie znaleziono biblioteki NVML ({last})")

    def sample(self, pids) -> dict:
        utils, used, proc_mem = [], 0, 0
        per_pid: dict[int, dict] = {}
        pidset = set(pids or ())
        for h in self._handles:
            u = _NvmlUtil()
            if self._lib.nvmlDeviceGetUtilizationRates(h, ctypes.byref(u)) == 0:
                utils.append(float(u.gpu))
            m = _NvmlMem()
            if self._lib.nvmlDeviceGetMemoryInfo(h, ctypes.byref(m)) == 0:
                used += int(m.used)
            if self._proc_fn is not None and pidset:
                n = ctypes.c_uint(64)
                arr = (_NvmlProc * 64)()
                if self._proc_fn(h, ctypes.byref(n), arr) == 0:
                    for i in range(min(n.value, 64)):
                        pid = int(arr[i].pid)
                        if pid in pidset and arr[i].usedGpuMemory != _NVML_NOT_AVAILABLE:
                            mem_b = int(arr[i].usedGpuMemory)
                            proc_mem += mem_b
                            entry = per_pid.setdefault(pid, {"gpu_mem_dedicated": 0})
                            entry["gpu_mem_dedicated"] += mem_b
        out: dict = {"gpu_util_pct": max(utils) if utils else None, "gpu_mem_used": used}
        if proc_mem:
            out["proc_gpu_mem_dedicated"] = proc_mem
        if per_pid:
            out["per_pid"] = per_pid
        return out

    def info(self) -> dict:
        return {"backend": self.name, "driver": self._driver, "devices": self._devices}

    def close(self) -> None:
        try:
            self._lib.nvmlShutdown()
        except Exception:
            pass


# ---------------------------------------------------------------------- Windows PDH
class _PdhValue(ctypes.Union):
    _fields_ = [("longValue", ctypes.c_long), ("doubleValue", ctypes.c_double),
                ("largeValue", ctypes.c_longlong), ("AnsiStringValue", ctypes.c_char_p),
                ("WideStringValue", ctypes.c_wchar_p)]


class _PdhFmtCounterValue(ctypes.Structure):
    _fields_ = [("CStatus", ctypes.c_uint32), ("u", _PdhValue)]


class _PdhItem(ctypes.Structure):
    _fields_ = [("szName", ctypes.c_wchar_p), ("FmtValue", _PdhFmtCounterValue)]


_PDH_MORE_DATA = 0x800007D2
_PDH_FMT_DOUBLE = 0x00000200
_PDH_FMT_NOCAP100 = 0x00008000
_ENGINE_RE = re.compile(r"^pid_(\d+)_luid_(0x[0-9A-Fa-f]+_0x[0-9A-Fa-f]+)_phys_(\d+)_eng_(\d+)")
_PROCMEM_RE = re.compile(r"^pid_(\d+)_")


class WindowsPdhBackend(GpuBackend):
    name = "windows-pdh"

    def __init__(self):
        super().__init__("")
        if sys.platform != "win32":
            raise RuntimeError("PDH dostępne tylko w Windows")
        pdh = ctypes.WinDLL("pdh.dll")
        pdh.PdhOpenQueryW.restype = ctypes.c_uint32
        pdh.PdhOpenQueryW.argtypes = [ctypes.c_wchar_p, ctypes.c_void_p, ctypes.POINTER(ctypes.c_void_p)]
        pdh.PdhAddEnglishCounterW.restype = ctypes.c_uint32
        pdh.PdhAddEnglishCounterW.argtypes = [ctypes.c_void_p, ctypes.c_wchar_p, ctypes.c_void_p,
                                              ctypes.POINTER(ctypes.c_void_p)]
        pdh.PdhCollectQueryData.restype = ctypes.c_uint32
        pdh.PdhCollectQueryData.argtypes = [ctypes.c_void_p]
        pdh.PdhGetFormattedCounterArrayW.restype = ctypes.c_uint32
        pdh.PdhGetFormattedCounterArrayW.argtypes = [ctypes.c_void_p, ctypes.c_uint32,
                                                     ctypes.POINTER(ctypes.c_uint32),
                                                     ctypes.POINTER(ctypes.c_uint32), ctypes.c_void_p]
        pdh.PdhCloseQuery.restype = ctypes.c_uint32
        pdh.PdhCloseQuery.argtypes = [ctypes.c_void_p]
        self._pdh = pdh
        self._query = ctypes.c_void_p()
        st = pdh.PdhOpenQueryW(None, None, ctypes.byref(self._query))
        if st != 0:
            raise RuntimeError(f"PdhOpenQuery: 0x{st:08X}")
        self._c_engine = self._add(r"\GPU Engine(*)\Utilization Percentage")
        self._c_proc_ded = self._add(r"\GPU Process Memory(*)\Dedicated Usage")
        self._c_proc_sh = self._add(r"\GPU Process Memory(*)\Shared Usage")
        self._c_adapter = self._add(r"\GPU Adapter Memory(*)\Dedicated Usage")
        if not any((self._c_engine, self._c_proc_ded, self._c_proc_sh, self._c_adapter)):
            self._pdh.PdhCloseQuery(self._query)
            raise RuntimeError("liczniki PDH GPU niedostępne w tym środowisku")
        if pdh.PdhCollectQueryData(self._query) != 0:
            self._pdh.PdhCloseQuery(self._query)
            raise RuntimeError("PdhCollectQueryData nie powiodło się")
        if not self._array(self._c_adapter) and not self._array(self._c_proc_ded):
            raise RuntimeError("brak liczników GPU (brak GPU lub brak dostępu)")
        self._adapters = sorted(self._array(self._c_adapter).keys())

    def _add(self, path):
        h = ctypes.c_void_p()
        st = self._pdh.PdhAddEnglishCounterW(self._query, path, None, ctypes.byref(h))
        return h if st == 0 else None

    def _array(self, counter) -> dict:
        if not counter:
            return {}
        size, count = ctypes.c_uint32(0), ctypes.c_uint32(0)
        fmt = _PDH_FMT_DOUBLE | _PDH_FMT_NOCAP100
        st = self._pdh.PdhGetFormattedCounterArrayW(counter, fmt, ctypes.byref(size),
                                                    ctypes.byref(count), None)
        if st != _PDH_MORE_DATA or size.value == 0:
            return {}
        buf = (ctypes.c_byte * size.value)()
        st = self._pdh.PdhGetFormattedCounterArrayW(counter, fmt, ctypes.byref(size),
                                                    ctypes.byref(count), buf)
        if st != 0:
            return {}
        items = ctypes.cast(buf, ctypes.POINTER(_PdhItem))
        out: dict = {}
        for i in range(count.value):
            it = items[i]
            if it.FmtValue.CStatus in (0, 1) and it.szName:
                out[it.szName] = out.get(it.szName, 0.0) + it.FmtValue.u.doubleValue
        return out

    def sample(self, pids) -> dict:
        if self._pdh.PdhCollectQueryData(self._query) != 0:
            return {}
        pidset = {str(p) for p in (pids or ())}
        engines: dict = {}
        proc_engines: dict = {}
        pid_engines: dict[int, dict] = {}
        per_pid: dict[int, dict] = {int(p): {"gpu_util_pct": 0.0, "gpu_mem_dedicated": 0, "gpu_mem_shared": 0}
                                    for p in (pids or ())}
        for name, val in self._array(self._c_engine).items():
            m = _ENGINE_RE.match(name)
            if not m:
                continue
            key = (m.group(2), m.group(3), m.group(4))
            engines[key] = engines.get(key, 0.0) + val
            if m.group(1) in pidset:
                proc_engines[key] = proc_engines.get(key, 0.0) + val
                pid_i = int(m.group(1))
                pe = pid_engines.setdefault(pid_i, {})
                pe[key] = pe.get(key, 0.0) + val
        for pid_i, pe in pid_engines.items():
            if pe:
                per_pid.setdefault(pid_i, {})["gpu_util_pct"] = min(100.0, max(pe.values()))
        ded = 0.0
        for n, v in self._array(self._c_proc_ded).items():
            if (m := _PROCMEM_RE.match(n)) and m.group(1) in pidset:
                ded += v
                pid_i = int(m.group(1))
                per_pid.setdefault(pid_i, {})["gpu_mem_dedicated"] = int(
                    per_pid.get(pid_i, {}).get("gpu_mem_dedicated", 0) + v
                )
        sh = 0.0
        for n, v in self._array(self._c_proc_sh).items():
            if (m := _PROCMEM_RE.match(n)) and m.group(1) in pidset:
                sh += v
                pid_i = int(m.group(1))
                per_pid.setdefault(pid_i, {})["gpu_mem_shared"] = int(
                    per_pid.get(pid_i, {}).get("gpu_mem_shared", 0) + v
                )
        adapter = self._array(self._c_adapter)
        return {
            "gpu_util_pct": min(100.0, max(engines.values())) if engines else 0.0,
            "gpu_mem_used": int(sum(adapter.values())) if adapter else None,
            "proc_gpu_util_pct": min(100.0, max(proc_engines.values())) if proc_engines else 0.0,
            "proc_gpu_mem_dedicated": int(ded),
            "proc_gpu_mem_shared": int(sh),
            "per_pid": per_pid,
        }

    def info(self) -> dict:
        return {"backend": self.name, "adapters": self._adapters}

    def close(self) -> None:
        try:
            self._pdh.PdhCloseQuery(self._query)
        except Exception:
            pass


# ----------------------------------------------------------------------- łączenie
class CompositeBackend(GpuBackend):
    def __init__(self, backends):
        super().__init__("")
        self.backends = backends
        self.name = "+".join(b.name for b in backends)

    def sample(self, pids) -> dict:
        out: dict = {}
        per_pid: dict[int, dict] = {}
        for b in self.backends:  # pierwszy backend ma pierwszeństwo
            try:
                s = b.sample(pids)
                for k, v in s.items():
                    if k == "per_pid" and isinstance(v, dict):
                        for pid_i, pdata in v.items():
                            dst = per_pid.setdefault(pid_i, {})
                            for pk, pv in pdata.items():
                                if dst.get(pk) is None and pv is not None:
                                    dst[pk] = pv
                    elif out.get(k) is None and v is not None:
                        out[k] = v
            except Exception:
                pass
        if per_pid:
            out["per_pid"] = per_pid
        return out

    def info(self) -> dict:
        return {"backend": self.name, "details": [b.info() for b in self.backends]}

    def close(self) -> None:
        for b in self.backends:
            b.close()


def create_gpu_backend(preference: str = "auto") -> GpuBackend:
    preference = (preference or "auto").lower()
    if preference == "none":
        return GpuBackend("pomiar GPU wyłączony (--gpu none)")
    factories = {"nvml": NvmlBackend, "pdh": WindowsPdhBackend}
    order = ["nvml", "pdh"] if preference == "auto" else [preference]
    found, errors = [], []
    for key in order:
        if key not in factories:
            errors.append(f"{key}: nieznany backend")
            continue
        try:
            found.append(factories[key]())
        except Exception as exc:
            errors.append(f"{key}: {exc}")
    if not found:
        return GpuBackend("; ".join(errors) or "brak GPU")
    return found[0] if len(found) == 1 else CompositeBackend(found)
