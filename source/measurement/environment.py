"""Metadane środowiska uruchomienia — do opisu warunków eksperymentu w pracy."""
from __future__ import annotations

import hashlib
import os
import platform
import subprocess
import sys
from pathlib import Path

import psutil


def _cpu_model() -> str | None:
    try:
        if sys.platform == "win32":
            import winreg

            with winreg.OpenKey(winreg.HKEY_LOCAL_MACHINE,
                                r"HARDWARE\DESCRIPTION\System\CentralProcessor\0") as key:
                return str(winreg.QueryValueEx(key, "ProcessorNameString")[0]).strip()
        if sys.platform.startswith("linux"):
            with open("/proc/cpuinfo", encoding="utf-8", errors="replace") as fh:
                for line in fh:
                    if line.lower().startswith("model name"):
                        return line.split(":", 1)[1].strip()
        if sys.platform == "darwin":
            return subprocess.run(["sysctl", "-n", "machdep.cpu.brand_string"], capture_output=True,
                                  text=True, timeout=5).stdout.strip() or None
    except Exception:
        pass
    return platform.processor() or None


def _windows_display_adapters() -> list[dict]:
    """Nazwy kart graficznych z rejestru (bez WMI, bez uprawnień administratora)."""
    out = []
    try:
        import winreg

        base = r"SYSTEM\CurrentControlSet\Control\Class\{4d36e968-e325-11ce-bfc1-08002be10318}"
        with winreg.OpenKey(winreg.HKEY_LOCAL_MACHINE, base) as root:
            for i in range(64):
                try:
                    sub = winreg.EnumKey(root, i)
                except OSError:
                    break
                if not sub.isdigit():
                    continue
                try:
                    with winreg.OpenKey(root, sub) as k:
                        name = winreg.QueryValueEx(k, "DriverDesc")[0]
                        entry = {"name": str(name)}
                        for val in ("HardwareInformation.qwMemorySize", "DriverVersion"):
                            try:
                                v = winreg.QueryValueEx(k, val)[0]
                                if isinstance(v, bytes):
                                    v = int.from_bytes(v[:8], "little")
                                entry["memory_bytes" if "Memory" in val else "driver"] = v
                            except OSError:
                                pass
                        out.append(entry)
                except OSError:
                    continue
    except Exception:
        pass
    return out


def _git_info(path: Path) -> dict:
    def run(*args):
        r = subprocess.run(["git", *args], cwd=str(path), capture_output=True, text=True, timeout=10)
        return r.stdout.strip() if r.returncode == 0 else None

    try:
        commit = run("rev-parse", "HEAD")
        if not commit:
            return {}
        status = run("status", "--porcelain")
        return {"commit": commit, "branch": run("rev-parse", "--abbrev-ref", "HEAD"),
                "dirty": bool(status), "changed_files": status.splitlines()[:50] if status else []}
    except Exception:
        return {}


def file_sha256(path) -> str | None:
    try:
        return hashlib.sha256(Path(path).read_bytes()).hexdigest()
    except OSError:
        return None


def loaded_packages() -> dict:
    """Wersje *wszystkich* zewnętrznych pakietów zaimportowanych przez eksperyment.

    Lista nie jest zakodowana na sztywno — jeśli w przyszłości skrypt zacznie
    używać np. lightgbm albo torch, jego wersja pojawi się tu automatycznie.
    """
    try:
        from importlib import metadata

        mapping = metadata.packages_distributions()
    except Exception:
        return {}
    stdlib = getattr(sys, "stdlib_module_names", set())
    result = {}
    for top in sorted({m.split(".", 1)[0] for m in list(sys.modules)}):
        if top in stdlib or top.startswith("_") or top == "measurement":
            continue
        for dist in mapping.get(top, []):
            try:
                result[dist] = metadata.version(dist)
            except Exception:
                pass
    return result


def collect_environment(script_path=None, gpu_info=None) -> dict:
    vm = psutil.virtual_memory()
    try:
        freq = psutil.cpu_freq()
        freq_mhz = round(freq.max or freq.current) if freq else None
    except Exception:
        freq_mhz = None
    env = {
        "hostname": platform.node(),
        "os": f"{platform.system()} {platform.release()} ({platform.version()})",
        "machine": platform.machine(),
        "python": sys.version.split()[0],
        "python_implementation": platform.python_implementation(),
        "python_executable": sys.executable,
        "cpu_model": _cpu_model(),
        "cpu_physical_cores": psutil.cpu_count(logical=False),
        "cpu_logical_cores": psutil.cpu_count(logical=True),
        "cpu_max_freq_mhz": freq_mhz,
        "ram_total_bytes": vm.total,
        "gpu": gpu_info or {},
        "packages": loaded_packages(),
        "env_vars": {k: os.environ[k] for k in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS",
                                                 "CUDA_VISIBLE_DEVICES", "MPLBACKEND") if k in os.environ},
    }
    if sys.platform == "win32":
        env["display_adapters"] = _windows_display_adapters()
    if script_path:
        env["git"] = _git_info(Path(script_path).resolve().parent)
    return env
