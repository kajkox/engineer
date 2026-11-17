"""Uruchamianie skryptów eksperymentów z pomiarem oraz agregacja i porównanie wyników."""
from __future__ import annotations

import argparse
import csv
import json
import os
import re
import subprocess
import sys
import tokenize
from contextlib import contextmanager
from pathlib import Path

from .monitor import DEFAULT_RESULTS_DIR, ExperimentMonitor, measurement_disabled
from .report import fmt_bytes, fmt_dur, fmt_pct

_SOURCE_DIR = Path(__file__).resolve().parent.parent
_TWO_DIGIT_RE = re.compile(r"^(\d{2})_.*\.py$", re.IGNORECASE)


def discover_scripts(source_dir: Path | str = _SOURCE_DIR, include_prep: bool = False) -> list[Path]:
    """Automatycznie wykrywa skrypty eksperymentów zaczynające się od 2 cyfr w ``source/``.

    Odporne na przyszłe zmiany: dodanie np. ``04_nowy_model.py`` lub ``21_test.py``
    automatycznie włączy skrypt do listy bez edycji modułu pomiarowego.
    Domyślnie pomija skrypty przygotowania zbioru (``*prepare*``), chyba że
    ``include_prep=True``.
    """
    src = Path(source_dir).resolve()
    found = []
    for p in sorted(src.glob("[0-9][0-9]_*.py")):
        if not include_prep and "prepare" in p.stem.lower():
            continue
        found.append(p)
    return found


def resolve_script(target: str, source_dir: Path | str = _SOURCE_DIR) -> Path:
    """Pozwala podać pełną ścieżkę, samą nazwę pliku albo dwucyfrowy prefiks (np. ``01``, ``13``)."""
    cand = Path(target)
    if cand.is_file():
        return cand.resolve()
    src = Path(source_dir).resolve()
    in_src = src / target
    if in_src.is_file():
        return in_src.resolve()
    if not target.endswith(".py") and (src / f"{target}.py").is_file():
        return (src / f"{target}.py").resolve()
    if re.fullmatch(r"\d{2}", target.strip()):
        matches = sorted(src.glob(f"{target.strip()}_*.py"))
        if len(matches) == 1:
            return matches[0].resolve()
        if len(matches) > 1:
            names = ", ".join(m.name for m in matches)
            raise FileNotFoundError(f"Prefiks '{target}' pasuje do kilku plików: {names}")
    raise FileNotFoundError(f"Nie znaleziono skryptu eksperymentu dla: {target!r}")


@contextmanager
def _non_blocking_matplotlib(disable_show: bool):
    """Wyłącza blokujące okno ``plt.show()`` podczas pomiaru, aby czas oczekiwania
    na zamknięcie okna przez użytkownika nie fałszował czasu wykonania sekcji.
    Zapis wykresów (``plt.savefig``) działa normalnie.
    """
    if not disable_show:
        yield
        return
    prev_backend = os.environ.get("MPLBACKEND")
    os.environ["MPLBACKEND"] = "Agg"
    orig_show = None
    plt_mod = None
    try:
        import matplotlib
        matplotlib.use("Agg", force=True)
        import matplotlib.pyplot as plt
        plt_mod = plt
        orig_show = plt.show
        plt.show = lambda *args, **kwargs: None
    except Exception:
        pass
    try:
        yield
    finally:
        if plt_mod is not None and orig_show is not None:
            plt_mod.show = orig_show
        if prev_backend is None:
            os.environ.pop("MPLBACKEND", None)
        else:
            os.environ["MPLBACKEND"] = prev_backend


def run_script(
    script_path: Path | str,
    script_args: list[str] | None = None,
    *,
    name: str | None = None,
    output_dir: Path | str | None = None,
    run_dir: Path | str | None = None,
    interval: float = 0.25,
    gpu: str = "auto",
    sampler: str = "process",
    trace_scope: str = "script",
    trace_backend: str = "auto",
    baseline_seconds: float = 1.0,
    no_show: bool = True,
    plot: bool = True,
    verbose: bool = True,
) -> dict | None:
    """Kompiluje i uruchamia wskazany skrypt Pythona pod nadzorem ``ExperimentMonitor``."""
    path = resolve_script(str(script_path))
    args = list(script_args or [])

    with tokenize.open(path) as fh:
        source = fh.read()
    code = compile(source, str(path), "exec")

    if measurement_disabled():
        globs = {"__name__": "__main__", "__file__": str(path), "__package__": None, "__cached__": None}
        exec(code, globs)
        return None

    old_argv = sys.argv[:]
    old_path0 = sys.path[0] if sys.path else None
    script_dir = str(path.parent)
    if script_dir not in sys.path:
        sys.path.insert(0, script_dir)
    sys.argv = [str(path), *args]

    mon = ExperimentMonitor(
        name=name or path.stem,
        script_path=path,
        script_args=args,
        trace_code=code,
        trace_scope=trace_scope,
        trace_backend=trace_backend,
        project_dir=path.parent,
        output_dir=output_dir,
        run_dir=run_dir,
        interval=interval,
        gpu=gpu,
        sampler=sampler,
        baseline_seconds=baseline_seconds,
        plot=plot,
        verbose=verbose,
        extra_settings={"matplotlib_no_show": no_show},
    )
    globs = {
        "__name__": "__main__",
        "__file__": str(path),
        "__package__": None,
        "__cached__": None,
    }
    try:
        with _non_blocking_matplotlib(no_show):
            with mon:
                exec(code, globs)
    finally:
        sys.argv = old_argv
        if old_path0 is not None and sys.path and sys.path[0] != old_path0:
            sys.path[0] = old_path0
    return mon.result


def compare_runs(results_dir: Path | str = DEFAULT_RESULTS_DIR, write_files: bool = True) -> list[dict]:
    """Zbiera najnowsze pomiary każdego eksperymentu z ``results/measurements/``
    i tworzy zbiorczą tabelę porównawczą (Markdown + CSV).
    """
    root = Path(results_dir).resolve()
    if not root.exists():
        return []
    rows = []
    for exp_dir in sorted(p for p in root.iterdir() if p.is_dir()):
        summaries = sorted(exp_dir.glob("*/summary.json"))
        if not summaries:
            continue
        latest = summaries[-1]
        try:
            data = json.loads(latest.read_text(encoding="utf-8"))
        except Exception:
            continue
        exp = data.get("experiment") or {}
        tot = data.get("totals") or {}
        procs = data.get("processes") or []
        secs = [
            s for s in (data.get("sections") or [])
            if s.get("executed") and s.get("index") is not None and s.get("title") != "(początek pliku)"
        ]
        if not secs:
            secs = [s for s in (data.get("sections") or []) if s.get("executed") and s.get("index") is not None]
        top_sec = max(secs, key=lambda s: s.get("wall_s") or 0.0) if secs else None
        rows.append({
            "experiment": exp.get("name"),
            "run_dir": str(latest.parent.relative_to(root)),
            "status": exp.get("status"),
            "started_at": exp.get("started_at"),
            "wall_s": tot.get("wall_s"),
            "cpu_main_s": tot.get("cpu_main_process_s"),
            "cpu_tree_s": tot.get("cpu_process_tree_s"),
            "avg_cores": tot.get("avg_cores_used"),
            "cpu_mean_pct": tot.get("cpu_mean_pct"),
            "cpu_peak_pct": tot.get("cpu_peak_pct"),
            "ram_peak_exact_bytes": tot.get("ram_peak_exact_main_bytes"),
            "ram_peak_tree_bytes": tot.get("ram_peak_bytes"),
            "ram_mean_tree_bytes": tot.get("ram_mean_bytes"),
            "gpu_util_mean_pct": tot.get("gpu_util_mean_pct"),
            "gpu_util_peak_pct": tot.get("gpu_util_peak_pct"),
            "proc_gpu_util_peak_pct": tot.get("proc_gpu_util_peak_pct"),
            "gpu_mem_peak_bytes": tot.get("gpu_mem_peak_bytes"),
            "io_read_bytes": tot.get("io_read_bytes"),
            "io_write_bytes": tot.get("io_write_bytes"),
            "n_processes": len(procs),
            "longest_section": top_sec.get("title") if top_sec else None,
            "longest_section_wall_s": top_sec.get("wall_s") if top_sec else None,
        })

    if write_files and rows:
        csv_path = root / "comparison.csv"
        with open(csv_path, "w", newline="", encoding="utf-8-sig") as fh:
            w = csv.DictWriter(fh, fieldnames=list(rows[0].keys()))
            w.writeheader()
            w.writerows(rows)

        md_lines = [
            "# Zbiorcze porównanie pomiarów eksperymentów\n",
            "| Eksperyment | Status | Czas (wall) | Czas CPU (drzewo) | Śr. rdzenie | Procesy (PID) | RAM szczyt | GPU szczyt | Najdłuższa sekcja |",
            "|---|---|---|---|---|---|---|---|---|",
        ]
        for r in rows:
            sec_info = (
                f"{r['longest_section']} ({fmt_dur(r['longest_section_wall_s'])})"
                if r.get("longest_section")
                else "—"
            )
            ram_b = max(r.get("ram_peak_exact_bytes") or 0, r.get("ram_peak_tree_bytes") or 0) or None
            gpu_p = r.get("proc_gpu_util_peak_pct")
            if gpu_p is None:
                gpu_p = r.get("gpu_util_peak_pct")
            cores_str = "—" if r["avg_cores"] is None else f"{r['avg_cores']:.2f}"
            md_lines.append(
                f"| `{r['experiment']}` | {r['status']} | {fmt_dur(r['wall_s'])} | "
                f"{fmt_dur(r['cpu_tree_s'] or r['cpu_main_s'])} | "
                f"{cores_str} | "
                f"{r['n_processes']} | {fmt_bytes(ram_b)} | {fmt_pct(gpu_p)} | {sec_info} |"
            )
        md_path = root / "comparison.md"
        md_path.write_text("\n".join(md_lines) + "\n", encoding="utf-8")
        print(f"[pomiar] Zapisano porównanie eksperymentów:\n  - {md_path}\n  - {csv_path}")
    return rows


def _build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(
        prog="measure.py",
        description=(
            "Uruchamia skrypty eksperymentów z pomiarem czasu (całkowitego, per proces, per sekcja i linia kodu) "
            "oraz zużycia zasobów (RAM, CPU, GPU, dysk I/O)."
        ),
    )
    p.add_argument(
        "targets",
        nargs="*",
        help="Ścieżki do skryptów lub ich dwucyfrowe prefiksy (np. 01 02 03 11 12 13). "
             "Dla pojedynczego skryptu argumenty po '--' są przekazywane do skryptu.",
    )
    p.add_argument("--all", action="store_true", help="Zmierz kolejno wszystkie skrypty eksperymentów w source/ (w osobnych procesach).")
    p.add_argument("--include-prep", action="store_true", help="Z --all uwzględnij również skrypt przygotowania danych (10_prepare_cic_dataset.py).")
    p.add_argument("--compare", action="store_true", help="Wygeneruj zbiorczą tabelę porównawczą dotychczasowych pomiarów.")
    p.add_argument("--name", help="Własna nazwa eksperymentu (gdy uruchamiany jest jeden skrypt).")
    p.add_argument("--output-dir", default=str(DEFAULT_RESULTS_DIR), help="Katalog główny wyników pomiarów (domyślnie: results/measurements).")
    p.add_argument("--interval", type=float, default=0.25, help="Interwał próbkowania zasobów w sekundach (domyślnie: 0.25).")
    p.add_argument("--baseline", type=float, default=1.0, help="Czas pomiaru tła przed startem skryptu w sekundach (domyślnie: 1.0).")
    p.add_argument("--gpu", choices=("auto", "nvml", "pdh", "none"), default="auto", help="Backend pomiaru GPU (domyślnie: auto).")
    p.add_argument("--sampler", choices=("process", "thread"), default="process", help="Tryb próbnika zasobów (domyślnie: osobny proces).")
    p.add_argument("--scope", choices=("script", "project"), default="script", help="Zakres śledzenia linii kodu (script lub cały project).")
    p.add_argument("--trace-backend", choices=("auto", "monitoring", "settrace", "off"), default="auto", help="Backend śledzenia linii kodu.")
    p.add_argument("--show-plots", action="store_true", help="Pozwól na otwieranie okien plt.show() (domyślnie wyłączone, by nie zawyżać czasu).")
    p.add_argument("--no-resource-plot", action="store_true", help="Nie generuj wykresu resources.png.")
    p.add_argument("--quiet", action="store_true", help="Nie wypisuj podsumowania w konsoli.")
    return p


def main(argv: list[str] | None = None) -> int:
    argv = list(sys.argv[1:] if argv is None else argv)
    script_args: list[str] = []
    if "--" in argv:
        sep = argv.index("--")
        script_args = argv[sep + 1:]
        argv = argv[:sep]

    parser = _build_parser()
    args = parser.parse_args(argv)

    if args.compare and not args.targets and not args.all:
        compare_runs(args.output_dir, write_files=True)
        return 0

    targets: list[Path] = []
    if args.all:
        targets = discover_scripts(_SOURCE_DIR, include_prep=args.include_prep)
    elif args.targets:
        targets = [resolve_script(t) for t in args.targets]
    else:
        parser.print_help()
        return 1

    # Jeśli uruchamiamy wiele skryptów naraz (np. --all lub `01 02 03`), każdy
    # odpalamy w świeżym procesie Pythona, aby szczytowy RAM (peak_wset) i stan
    # bibliotek były całkowicie odizolowane między eksperymentami.
    if len(targets) > 1:
        exit_code = 0
        for idx, script in enumerate(targets, 1):
            print(f"\n>>> [{idx}/{len(targets)}] Uruchamianie pomiaru: {script.name} <<<", flush=True)
            cmd = [
                sys.executable,
                str(_SOURCE_DIR / "measure.py"),
                str(script),
                "--output-dir", str(args.output_dir),
                "--interval", str(args.interval),
                "--baseline", str(args.baseline),
                "--gpu", args.gpu,
                "--sampler", args.sampler,
                "--scope", args.scope,
                "--trace-backend", args.trace_backend,
            ]
            if args.show_plots:
                cmd.append("--show-plots")
            if args.no_resource_plot:
                cmd.append("--no-resource-plot")
            if args.quiet:
                cmd.append("--quiet")
            rc = subprocess.call(cmd)
            if rc != 0:
                exit_code = rc
        compare_runs(args.output_dir, write_files=True)
        return exit_code

    run_script(
        targets[0],
        script_args,
        name=args.name,
        output_dir=args.output_dir,
        interval=args.interval,
        gpu=args.gpu,
        sampler=args.sampler,
        trace_scope=args.scope,
        trace_backend=args.trace_backend,
        baseline_seconds=args.baseline,
        no_show=not args.show_plots,
        plot=not args.no_resource_plot,
        verbose=not args.quiet,
    )
    if args.compare:
        compare_runs(args.output_dir, write_files=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
