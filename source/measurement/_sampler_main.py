"""Punkt wejścia procesu próbnika (uruchamiany przez ExperimentMonitor).

Użycie wewnętrzne:  python _sampler_main.py '<json z parametrami>'
"""
import json
import sys
from pathlib import Path

if __package__ in (None, ""):
    sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from measurement._shared import StateBuffer  # noqa: E402
from measurement.sampler import SamplerCore  # noqa: E402


def main() -> int:
    cfg = json.loads(sys.argv[1])
    state = StateBuffer.attach(cfg["shm_name"])
    try:
        core = SamplerCore(cfg["target_pid"], state, cfg["interval"], cfg["gpu"], cfg["csv_path"])
        core.run()
        tmp = cfg["result_path"] + ".tmp"
        with open(tmp, "w", encoding="utf-8") as fh:
            json.dump(core.result(), fh)
        Path(tmp).replace(cfg["result_path"])
    finally:
        state.close()
    return 0


if __name__ == "__main__":
    sys.exit(main())
