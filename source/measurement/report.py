"""Budowa wyniku pomiaru oraz zapis plików: JSON, CSV, Markdown, wykres PNG."""
from __future__ import annotations

import csv
import json
import linecache
import math
from pathlib import Path

from .sampler import RAW_FIELDS

SCHEMA_VERSION = 1
OUTSIDE_TITLE = "(poza kodem skryptu: start/koniec pomiaru)"
MiB = 1024 ** 2


# ====================================================================== formatowanie
def fmt_dur(s) -> str:
    if s is None or (isinstance(s, float) and math.isnan(s)):
        return "—"
    if s < 1:
        return f"{s * 1000:.0f} ms"
    if s < 60:
        return f"{s:.2f} s"
    if s < 3600:
        return f"{int(s // 60)} min {s % 60:04.1f} s"
    return f"{int(s // 3600)} h {int(s % 3600 // 60)} min"


def fmt_bytes(b) -> str:
    if b is None:
        return "—"
    if abs(b) >= 1024 ** 3:
        return f"{b / 1024 ** 3:.2f} GiB"
    return f"{b / MiB:.0f} MiB"


def fmt_pct(p, digits=0) -> str:
    return "—" if p is None else f"{p:.{digits}f}%"


# ====================================================================== agregaty
def merge_aggs(aggs) -> dict:
    out: dict = {}
    for agg in aggs:
        for f, (n, s, m) in (agg or {}).items():
            cur = out.get(f)
            if cur is None:
                out[f] = [n, s, m]
            else:
                cur[0] += n
                cur[1] += s
                cur[2] = max(cur[2], m)
    return out


def _mean(agg, f):
    v = agg.get(f)
    return v[1] / v[0] if v and v[0] else None


def _max(agg, f):
    v = agg.get(f)
    return v[2] if v else None


def _sum(agg, f):
    v = agg.get(f)
    return v[1] if v else None


def resource_stats(agg: dict) -> dict:
    """Statystyki zasobów z agregatu próbek (wspólne dla sekcji, linii, etapów)."""
    peak = [x for x in (_max(agg, "rss_peak_interval"), _max(agg, "rss")) if x is not None]
    n = agg.get("rss", [0])[0] if agg.get("rss") else 0
    return {
        "n_samples": n,
        "ram_peak_bytes": max(peak) if peak else None,
        "ram_mean_bytes": _mean(agg, "rss"),
        "cpu_mean_pct": _mean(agg, "cpu_pct"),
        "cpu_peak_pct": _max(agg, "cpu_pct"),
        "sys_cpu_mean_pct": _mean(agg, "sys_cpu_pct"),
        "sys_ram_peak_bytes": _max(agg, "sys_mem_used"),
        "gpu_util_mean_pct": _mean(agg, "gpu_util_pct"),
        "gpu_util_peak_pct": _max(agg, "gpu_util_pct"),
        "gpu_mem_peak_bytes": _max(agg, "gpu_mem_used"),
        "proc_gpu_util_mean_pct": _mean(agg, "proc_gpu_util_pct"),
        "proc_gpu_util_peak_pct": _max(agg, "proc_gpu_util_pct"),
        "proc_gpu_mem_dedicated_peak_bytes": _max(agg, "proc_gpu_mem_dedicated"),
        "proc_gpu_mem_shared_peak_bytes": _max(agg, "proc_gpu_mem_shared"),
        "io_read_bytes": _sum(agg, "io_read_delta"),
        "io_write_bytes": _sum(agg, "io_write_delta"),
    }


# ====================================================================== wynik
def build_result(*, meta, settings, env, t0, t_end, cpu_s, exact_peak_rss, tracer, sampler,
                 stage_stats, stage_paths, stage_events, notes) -> dict:
    wall = t_end - t0
    aggs = sampler.get("aggs", {}) or {}
    loc_aggs = aggs.get("loc", {}) or {}
    stage_aggs = aggs.get("stage", {}) or {}
    total_agg = aggs.get("total", {}) or {}
    base_agg = aggs.get("baseline", {}) or {}
    n_logical = (env or {}).get("cpu_logical_cores") or 1

    tree_cpu = _sum(total_agg, "cpu_time_delta")
    totals = {
        "wall_s": wall,
        "cpu_main_process_s": cpu_s,
        "cpu_process_tree_s": tree_cpu,
        "avg_cores_used": max(cpu_s, tree_cpu or 0) / wall if wall > 0 else None,
        "ram_peak_exact_main_bytes": exact_peak_rss,
        **resource_stats(total_agg),
    }
    totals["cpu_mean_pct_of_all_cores"] = (totals["cpu_mean_pct"] / n_logical
                                           if totals["cpu_mean_pct"] is not None else None)
    baseline = {
        "n_samples": base_agg.get("sys_cpu_pct", [0])[0] if base_agg.get("sys_cpu_pct") else 0,
        "sys_cpu_mean_pct": _mean(base_agg, "sys_cpu_pct"),
        "sys_ram_used_mean_bytes": _mean(base_agg, "sys_mem_used"),
        "process_ram_mean_bytes": _mean(base_agg, "rss"),
        "gpu_util_mean_pct": _mean(base_agg, "gpu_util_pct"),
        "gpu_mem_used_mean_bytes": _mean(base_agg, "gpu_mem_used"),
    }
    if totals["gpu_mem_peak_bytes"] is not None and baseline["gpu_mem_used_mean_bytes"] is not None:
        totals["gpu_mem_peak_above_baseline_bytes"] = (totals["gpu_mem_peak_bytes"]
                                                       - baseline["gpu_mem_used_mean_bytes"])
    if totals["sys_ram_peak_bytes"] is not None and baseline["sys_ram_used_mean_bytes"] is not None:
        totals["sys_ram_peak_above_baseline_bytes"] = (totals["sys_ram_peak_bytes"]
                                                       - baseline["sys_ram_used_mean_bytes"])

    sections, lines = [], []
    all_notes = list(notes)
    if tracer is not None:
        sections, lines = _sections_and_lines(tracer, loc_aggs, wall)
        if tracer.disabled_hot:
            descr = ", ".join(f"{Path(tracer.loc_keys[l][0]).name}:{tracer.loc_keys[l][1]}"
                              for l in sorted(tracer.disabled_hot)[:10])
            all_notes.append(f"Linie wykonywane >= {tracer.hot_line_limit} razy ({descr}) zostały po tym "
                             "progu wyłączone ze śledzenia; ich dalszy czas przypisano linii wywołującej.")
        if len(tracer.transitions) >= tracer.timeline_cap:
            all_notes.append("Przebieg sekcji w czasie na wykresie jest obcięty (bardzo wiele przejść).")
        if tracer.callback_errors:
            all_notes.append(f"Błędy wewnętrzne śledzenia linii: {tracer.callback_errors}.")

    stages = _stages(stage_stats, stage_aggs, wall)
    processes = _processes(sampler.get("processes", []), t0, wall, cpu_s, exact_peak_rss,
                           sampler.get("interval_s") or settings.get("sampling_interval_s") or 0.25)

    interval = sampler.get("interval_s")
    gap = sampler.get("max_gap_s")
    if interval and gap and gap > 4 * interval and gap > 1.0:
        all_notes.append(f"Największa przerwa między próbkami: {gap:.2f} s (zadany interwał {interval} s) — "
                         "system był mocno obciążony lub próbnik był blokowany.")
    for err in sampler.get("errors", []) or []:
        all_notes.append(f"Próbnik: {err}")
    gpu_info = sampler.get("gpu") or {}
    if gpu_info.get("backend", "none") == "none":
        all_notes.append(f"Pomiar GPU niedostępny: {gpu_info.get('reason', 'brak danych')}.")

    return {
        "schema_version": SCHEMA_VERSION,
        "experiment": meta,
        "settings": {**settings, "n_samples": sampler.get("n_samples"),
                     "sampler_cpu_s": sampler.get("sampler_cpu_s"), "max_sample_gap_s": gap},
        "environment": env,
        "baseline": baseline,
        "totals": totals,
        "processes": processes,
        "sections": sections,
        "lines": lines,
        "stages": stages,
        "notes": all_notes,
    }


def _sections_and_lines(tracer, loc_aggs, wall):
    n = len(tracer.loc_keys)
    by_section: dict = {}
    for lid in range(1, n):
        by_section.setdefault(tracer.loc_section[lid], []).append(lid)
    gsid_of = {(f, sec.index): g for g, item in enumerate(tracer.sections) if item for f, sec in [item]}

    script = tracer._script_file
    files = sorted(tracer.section_maps().keys(), key=lambda f: (f != script, f))
    sections = []
    for fname in files:
        smap = tracer.section_maps()[fname]
        for sec in smap.sections:
            gsid = gsid_of.get((fname, sec.index))
            lids = by_section.get(gsid, []) if gsid else []
            w = sum(tracer.loc_wall[l] for l in lids)
            c = sum(tracer.loc_cpu[l] for l in lids)
            agg = merge_aggs(loc_aggs.get(str(l)) for l in lids)
            sections.append({
                "file": smap.short_name, "index": sec.index, "title": sec.title,
                "start_line": sec.start_line, "end_line": sec.end_line,
                "executed": any(tracer.loc_hits[l] for l in lids),
                "entries": tracer.section_entries[gsid] if gsid else 0,
                "wall_s": w, "wall_pct": 100 * w / wall if wall > 0 else None,
                "cpu_s": c, "avg_cores": c / w if w > 1e-9 else None,
                **resource_stats(agg),
            })
    w0 = tracer.loc_wall[0]
    agg0 = loc_aggs.get("0") or {}
    if w0 > 5e-4 or agg0:
        sections.append({"file": None, "index": None, "title": OUTSIDE_TITLE, "start_line": None,
                         "end_line": None, "executed": True, "entries": None, "wall_s": w0,
                         "wall_pct": 100 * w0 / wall if wall > 0 else None, "cpu_s": tracer.loc_cpu[0],
                         "avg_cores": tracer.loc_cpu[0] / w0 if w0 > 1e-9 else None,
                         **resource_stats(agg0)})

    order = sorted(range(1, n), key=lambda l: tracer.loc_wall[l], reverse=True)
    lines = []
    for lid in order[:40]:
        fname, ln = tracer.loc_keys[lid]
        sec = tracer.sections[tracer.loc_section[lid]][1]
        w = tracer.loc_wall[lid]
        lines.append({
            "file": Path(fname).name, "line": ln, "code": linecache.getline(fname, ln).strip()[:120],
            "section": sec.title, "hits": tracer.loc_hits[lid], "hot_disabled": lid in tracer.disabled_hot,
            "wall_s": w, "wall_pct": 100 * w / wall if wall > 0 else None, "cpu_s": tracer.loc_cpu[lid],
            **resource_stats(loc_aggs.get(str(lid)) or {}),
        })
    return sections, lines


def _processes(proc_list: list[dict], t0: float, total_wall: float, main_cpu_s: float,
               exact_peak_rss: int | None, interval_s: float) -> list[dict]:
    rows = []
    ordered = sorted(proc_list or [], key=lambda p: (not p.get("is_main", False), -p.get("cpu_s", 0.0), p.get("pid", 0)))
    for p in ordered:
        n = max(1, int(p.get("n_samples") or 1))
        is_main = bool(p.get("is_main"))
        if is_main:
            p_wall = total_wall
            p_cpu = max(main_cpu_s, float(p.get("cpu_s") or 0.0))
            p_ram_peak = max(int(p.get("ram_peak") or 0), int(exact_peak_rss or 0))
        else:
            span = max(0.0, float(p.get("last_t", 0.0)) - float(p.get("first_t", 0.0)))
            p_wall = min(total_wall, max(span, n * interval_s))
            p_cpu = float(p.get("cpu_s") or 0.0)
            p_ram_peak = int(p.get("ram_peak") or 0)
        gu_cnt = int(p.get("gpu_util_count") or 0)
        rows.append({
            "pid": p.get("pid"),
            "ppid": p.get("ppid"),
            "role": p.get("role"),
            "name": p.get("name"),
            "cmdline": p.get("cmdline"),
            "n_samples": p.get("n_samples"),
            "wall_s": p_wall,
            "wall_pct": 100.0 * p_wall / total_wall if total_wall > 0 else None,
            "cpu_s": p_cpu,
            "avg_cores": p_cpu / p_wall if p_wall > 1e-9 else None,
            "cpu_mean_pct": float(p.get("cpu_pct_sum") or 0.0) / n,
            "cpu_peak_pct": float(p.get("cpu_pct_peak") or 0.0),
            "ram_mean_bytes": float(p.get("ram_sum") or 0.0) / n,
            "ram_peak_bytes": p_ram_peak,
            "ram_private_peak_bytes": p.get("private_peak"),
            "threads_max": p.get("threads_max"),
            "io_read_bytes": p.get("io_read_bytes"),
            "io_write_bytes": p.get("io_write_bytes"),
            "gpu_util_mean_pct": float(p.get("gpu_util_sum") or 0.0) / gu_cnt if gu_cnt > 0 else None,
            "gpu_util_peak_pct": p.get("gpu_util_peak"),
            "gpu_mem_dedicated_peak_bytes": p.get("gpu_mem_dedicated_peak"),
            "gpu_mem_shared_peak_bytes": p.get("gpu_mem_shared_peak"),
        })
    return rows


def _stages(stage_stats, stage_aggs, wall):
    rows = []
    for path, st in sorted(stage_stats.items(), key=lambda kv: kv[1]["id"]):
        ids = [s["id"] for p, s in stage_stats.items() if p == path or p.startswith(path + "/")]
        agg = merge_aggs(stage_aggs.get(str(i)) for i in ids)
        rows.append({
            "stage": path, "depth": path.count("/"), "count": st["count"], "failed": st["failed"],
            "wall_s": st["wall_s"], "wall_pct": 100 * st["wall_s"] / wall if wall > 0 else None,
            "wall_mean_s": st["wall_s"] / st["count"], "wall_min_s": st["wall_min_s"],
            "wall_max_s": st["wall_max_s"], "cpu_s": st["cpu_s"] if st["main_thread"] else None,
            "avg_cores": st["cpu_s"] / st["wall_s"] if st["main_thread"] and st["wall_s"] > 1e-9 else None,
            "ram_delta_max_bytes": st["rss_delta_max"], **resource_stats(agg),
        })
    return rows


# ====================================================================== zapis
def _write_csv(path: Path, rows: list[dict]) -> None:
    if not rows:
        return
    keys = list(rows[0].keys())
    with open(path, "w", newline="", encoding="utf-8-sig") as fh:
        w = csv.DictWriter(fh, fieldnames=keys, extrasaction="ignore")
        w.writeheader()
        for r in rows:
            w.writerow({k: ("" if r.get(k) is None else r.get(k)) for k in keys})


def _convert_timeseries(raw_csv: Path, out_csv: Path, t0, tracer, stage_paths) -> dict:
    """Zamienia surowy CSV próbnika na czytelny (czas względny, plik/linia/sekcja, MiB)."""
    cols = {f: [] for f in ("t", "phase", "rss", "sys_mem_used", "cpu_pct", "sys_cpu_pct", "gpu_util_pct",
                            "proc_gpu_util_pct", "gpu_mem_used", "proc_gpu_mem")}
    if not raw_csv.exists():
        return cols
    phase_names = {0: "baseline", 1: "run", 2: "end"}

    def num(v):
        return float(v) if v not in ("", None) else None

    def mib(v):
        return round(v / MiB, 3) if v is not None else ""

    with open(raw_csv, newline="", encoding="utf-8") as fin, \
            open(out_csv, "w", newline="", encoding="utf-8-sig") as fout:
        reader = csv.DictReader(fin)
        w = csv.writer(fout)
        w.writerow(["t_s", "phase", "file", "line", "section", "stage", "ram_rss_mib", "ram_peak_interval_mib",
                    "ram_private_mib", "cpu_proc_pct", "threads", "n_procs", "io_read_mib", "io_write_mib",
                    "sys_cpu_pct", "sys_ram_used_mib", "sys_ram_pct", "gpu_util_pct", "gpu_mem_used_mib",
                    "proc_gpu_util_pct", "proc_gpu_mem_dedicated_mib", "proc_gpu_mem_shared_mib"])
        for r in reader:
            try:
                t = float(r["t_abs"]) - t0
                phase = int(float(r["phase"] or 0))
                lid = int(float(r["loc_id"] or 0))
                sid = int(float(r["stage_id"] or 0))
            except (ValueError, KeyError):
                continue
            fname = line = section = ""
            if tracer is not None and 0 < lid < len(tracer.loc_keys):
                f, line = tracer.loc_keys[lid]
                fname = Path(f).name
                section = tracer.sections[tracer.loc_section[lid]][1].title
            stage = stage_paths[sid] if 0 < sid < len(stage_paths) else ""
            v = {f: num(r.get(f)) for f in RAW_FIELDS[4:]}
            w.writerow([round(t, 4), phase_names.get(phase, phase), fname, line, section, stage,
                        mib(v["rss"]), mib(v["rss_peak_interval"]), mib(v["private"]),
                        "" if v["cpu_pct"] is None else round(v["cpu_pct"], 2),
                        "" if v["threads"] is None else int(v["threads"]),
                        "" if v["n_procs"] is None else int(v["n_procs"]),
                        mib(v["io_read_delta"]), mib(v["io_write_delta"]),
                        "" if v["sys_cpu_pct"] is None else round(v["sys_cpu_pct"], 2),
                        mib(v["sys_mem_used"]), "" if v["sys_mem_pct"] is None else v["sys_mem_pct"],
                        "" if v["gpu_util_pct"] is None else round(v["gpu_util_pct"], 2), mib(v["gpu_mem_used"]),
                        "" if v["proc_gpu_util_pct"] is None else round(v["proc_gpu_util_pct"], 2),
                        mib(v["proc_gpu_mem_dedicated"]), mib(v["proc_gpu_mem_shared"])])
            cols["t"].append(t)
            cols["phase"].append(phase)
            cols["rss"].append(v["rss"])
            cols["sys_mem_used"].append(v["sys_mem_used"])
            cols["cpu_pct"].append(v["cpu_pct"])
            cols["sys_cpu_pct"].append(v["sys_cpu_pct"])
            cols["gpu_util_pct"].append(v["gpu_util_pct"])
            cols["proc_gpu_util_pct"].append(v["proc_gpu_util_pct"])
            cols["gpu_mem_used"].append(v["gpu_mem_used"])
            pg = [x for x in (v["proc_gpu_mem_dedicated"], v["proc_gpu_mem_shared"]) if x is not None]
            cols["proc_gpu_mem"].append(sum(pg) if pg else None)
    raw_csv.unlink()
    return cols


def write_outputs(result, run_dir: Path, *, raw_csv: Path, t0, tracer, stage_paths, stage_events,
                  plot=True) -> None:
    run_dir = Path(run_dir)
    files = {"summary.json": "pełne wyniki (do dalszej analizy)", "report.md": "raport czytelny dla człowieka"}
    _write_csv(run_dir / "processes.csv", result.get("processes") or [])
    _write_csv(run_dir / "sections.csv", result["sections"])
    _write_csv(run_dir / "lines.csv", result["lines"])
    _write_csv(run_dir / "stages.csv", result["stages"])
    for name, descr in (("processes.csv", "czas i zasoby w podziale na procesy systemowe (PID)"),
                        ("sections.csv", "czas i zasoby per sekcja kodu"),
                        ("lines.csv", "najbardziej czasochłonne linie"),
                        ("stages.csv", "jawne etapy stage()")):
        if (run_dir / name).exists():
            files[name] = descr
    cols = _convert_timeseries(raw_csv, run_dir / "timeseries.csv", t0, tracer, stage_paths)
    if (run_dir / "timeseries.csv").exists():
        files["timeseries.csv"] = "przebieg zasobów w czasie (każda próbka)"
    if plot and cols["t"]:
        try:
            _plot(cols, result, tracer, stage_events, t0, run_dir / "resources.png")
            files["resources.png"] = "wykres zasobów w czasie z podziałem na sekcje"
        except Exception as exc:
            result["notes"].append(f"Nie udało się narysować wykresu: {exc!r}")
    result["files"] = files
    with open(run_dir / "summary.json", "w", encoding="utf-8") as fh:
        json.dump(result, fh, ensure_ascii=False, indent=2, default=str)
    (run_dir / "report.md").write_text(render_markdown(result), encoding="utf-8")


# ====================================================================== wykres
def _spans(tracer, stage_events, t0, t_end):
    """[(t_start, t_end, etykieta)] — sekcje (ze śledzenia) albo etapy najwyższego poziomu."""
    spans = []
    if tracer is not None and tracer.transitions:
        tr = tracer.transitions
        for i, (t, gsid) in enumerate(tr):
            end = tr[i + 1][0] if i + 1 < len(tr) else t_end
            f, sec = tracer.sections[gsid]
            spans.append((t - t0, end - t0, sec.title))
    else:
        for ts, te, path in stage_events:
            if "/" not in path:
                spans.append((ts - t0, te - t0, path))
    return spans


def _plot(cols, result, tracer, stage_events, t0, out_png: Path) -> None:
    from matplotlib.figure import Figure  # bez pyplot: nie zmienia stanu wykresów skryptu

    t = cols["t"]
    t_end = t0 + result["totals"]["wall_s"]
    n_logical = result["environment"].get("cpu_logical_cores") or 1
    has_gpu = any(v is not None for v in cols["gpu_util_pct"] + cols["proc_gpu_util_pct"])
    has_gpu_mem = any(v is not None for v in cols["gpu_mem_used"] + cols["proc_gpu_mem"])
    n_rows = 2 + int(has_gpu) + int(has_gpu_mem)
    fig = Figure(figsize=(13, 2.6 * n_rows + 1.2), dpi=120)
    axes = fig.subplots(n_rows, 1, sharex=True)

    def series(key, scale=1.0):
        return [v * scale if v is not None else float("nan") for v in cols[key]]

    ax = axes[0]
    ax.plot(t, series("rss", 1 / 1024 ** 3), label="RAM procesu eksperymentu (RSS, z potomnymi)", color="C0")
    ax.plot(t, series("sys_mem_used", 1 / 1024 ** 3), label="RAM zajęty w systemie", color="C7", ls="--", lw=1)
    ax.set_ylabel("RAM [GiB]")
    ax = axes[1]
    ax.plot(t, [v / n_logical if v == v else v for v in series("cpu_pct")],
            label=f"CPU procesu [% wszystkich {n_logical} rdzeni log.]", color="C3")
    ax.plot(t, series("sys_cpu_pct"), label="CPU systemu [%]", color="C7", ls="--", lw=1)
    ax.set_ylabel("CPU [%]")
    ax.set_ylim(0, 105)
    row = 2
    if has_gpu:
        ax = axes[row]
        ax.plot(t, series("gpu_util_pct"), label="GPU — całe urządzenie [%]", color="C2")
        ax.plot(t, series("proc_gpu_util_pct"), label="GPU — proces eksperymentu [%]", color="C4")
        ax.set_ylabel("GPU [%]")
        ax.set_ylim(0, 105)
        row += 1
    if has_gpu_mem:
        ax = axes[row]
        ax.plot(t, series("gpu_mem_used", 1 / MiB), label="Pamięć GPU — urządzenie", color="C2")
        ax.plot(t, series("proc_gpu_mem", 1 / MiB), label="Pamięć GPU — proces", color="C4")
        ax.set_ylabel("Pamięć GPU [MiB]")

    spans = _spans(tracer, stage_events, t0, t_end)
    totals: dict = {}
    for a, b, lab in spans:
        totals[lab] = totals.get(lab, 0.0) + (b - a)
    labels = sorted(totals, key=totals.get, reverse=True)[:14]
    palette = ["#4e79a7", "#f28e2b", "#e15759", "#76b7b2", "#59a14f", "#edc948", "#b07aa1",
               "#ff9da7", "#9c755f", "#bab0ac", "#86bcb6", "#d37295", "#a0cbe8", "#ffbe7d"]
    color = {lab: palette[i % len(palette)] for i, lab in enumerate(labels)}
    for a, b, lab in spans:
        if lab in color and b > a:
            for ax in axes:
                ax.axvspan(a, b, color=color[lab], alpha=0.18, lw=0)
    from matplotlib.patches import Patch

    handles = [Patch(color=color[l], alpha=0.4, label=f"{l[:45]} ({fmt_dur(totals[l])})") for l in labels]
    for ax in axes:
        ax.grid(alpha=0.3)
        ax.legend(loc="upper left", fontsize=7, framealpha=0.8)
    axes[-1].set_xlabel("czas od startu eksperymentu [s]")
    if handles:
        fig.legend(handles=handles, loc="lower center", ncol=3, fontsize=7, frameon=False,
                   title="Sekcje kodu (tło)" if tracer is not None else "Etapy (tło)", title_fontsize=8)
    exp = result["experiment"]
    fig.suptitle(f"{exp['name']} — {fmt_dur(result['totals']['wall_s'])}, start {exp['started_at']}",
                 fontsize=11)
    bottom = 0.06 + 0.025 * math.ceil(len(handles) / 3) if handles else 0.06
    fig.tight_layout(rect=(0, min(bottom, 0.4), 1, 0.97))
    fig.savefig(out_png)


# ====================================================================== markdown
def _res_cols(r) -> list[str]:
    gpu = r.get("proc_gpu_util_peak_pct")
    if gpu is None:
        gpu = r.get("gpu_util_peak_pct")
    return [fmt_bytes(r.get("ram_peak_bytes")), fmt_pct(r.get("cpu_mean_pct")), fmt_pct(gpu)]


def render_markdown(res: dict) -> str:
    exp, tot, env, base = res["experiment"], res["totals"], res["environment"], res["baseline"]
    st = res["settings"]
    L = []
    L.append(f"# Raport pomiaru: `{exp['name']}`\n")
    status = {"ok": "✅ zakończony poprawnie", "error": "❌ zakończony błędem",
              "interrupted": "⚠️ przerwany"}.get(exp["status"], exp["status"])
    L.append(f"- **Skrypt:** `{exp['script']}`" + (f" (argumenty: `{' '.join(exp['args'])}`)" if exp["args"] else ""))
    L.append(f"- **Start / koniec:** {exp['started_at']} → {exp['finished_at']}")
    L.append(f"- **Status:** {status} (kod wyjścia {exp['exit_code']})")
    git = env.get("git") or {}
    if git:
        L.append(f"- **Wersja kodu:** commit `{git.get('commit', '')[:10]}` ({git.get('branch')})"
                 + (" — **z niezacommitowanymi zmianami**" if git.get("dirty") else ""))
    if exp.get("script_sha256"):
        L.append(f"- **SHA-256 skryptu:** `{exp['script_sha256'][:16]}…`")
    L.append("")

    L.append("## Podsumowanie\n")
    L.append("| Metryka | Wartość |\n|---|---|")
    rows = [
        ("Czas całkowity (wall-clock)", fmt_dur(tot["wall_s"])),
        ("Czas CPU — proces główny (wszystkie wątki)", fmt_dur(tot["cpu_main_process_s"])),
        ("Czas CPU — drzewo procesów (z próbkowania)", fmt_dur(tot.get("cpu_process_tree_s"))),
        ("Średnio wykorzystane rdzenie", "—" if tot["avg_cores_used"] is None else f"{tot['avg_cores_used']:.2f}"),
        ("Średnie CPU procesu (% jednego rdzenia)", fmt_pct(tot["cpu_mean_pct"])),
        (f"Średnie CPU procesu (% wszystkich {env.get('cpu_logical_cores')} rdzeni)",
         fmt_pct(tot.get("cpu_mean_pct_of_all_cores"), 1)),
        ("Szczytowe CPU procesu (% jednego rdzenia)", fmt_pct(tot["cpu_peak_pct"])),
        ("Szczytowy RAM procesu — dokładny (high-water mark)", fmt_bytes(tot["ram_peak_exact_main_bytes"])),
        ("Szczytowy RAM drzewa procesów (próbkowanie)", fmt_bytes(tot["ram_peak_bytes"])),
        ("Średni RAM drzewa procesów", fmt_bytes(tot["ram_mean_bytes"])),
        ("Szczytowy RAM zajęty w systemie", fmt_bytes(tot["sys_ram_peak_bytes"])),
        ("Odczyt / zapis dysku (I/O)", f"{fmt_bytes(tot['io_read_bytes'])} / {fmt_bytes(tot['io_write_bytes'])}"),
        ("GPU — obciążenie urządzenia (średnie / szczyt)",
         f"{fmt_pct(tot['gpu_util_mean_pct'], 1)} / {fmt_pct(tot['gpu_util_peak_pct'])}"),
        ("GPU — obciążenie przez proces (średnie / szczyt)",
         f"{fmt_pct(tot['proc_gpu_util_mean_pct'], 1)} / {fmt_pct(tot['proc_gpu_util_peak_pct'])}"),
        ("GPU — szczytowa pamięć urządzenia", fmt_bytes(tot["gpu_mem_peak_bytes"])),
        ("GPU — szczytowa pamięć procesu (dedyk. / współdz.)",
         f"{fmt_bytes(tot['proc_gpu_mem_dedicated_peak_bytes'])} / {fmt_bytes(tot['proc_gpu_mem_shared_peak_bytes'])}"),
        ("Liczba próbek zasobów", f"{tot['n_samples']} (co {st['sampling_interval_s']} s)"),
    ]
    L += [f"| {a} | {b} |" for a, b in rows]
    L.append("")
    if base.get("n_samples"):
        L.append(f"*Stan bazowy przed startem ({st['baseline_s']} s): CPU systemu "
                 f"{fmt_pct(base['sys_cpu_mean_pct'], 1)}, RAM systemu {fmt_bytes(base['sys_ram_used_mean_bytes'])}"
                 + (f", GPU {fmt_pct(base['gpu_util_mean_pct'], 1)} / {fmt_bytes(base['gpu_mem_used_mean_bytes'])}"
                    if base.get("gpu_util_mean_pct") is not None else "") + ".*\n")

    if res.get("processes"):
        L.append("## Podział na procesy (drzewo procesów eksperymentu)\n")
        L.append("Każdy proces uruchomiony w ramach eksperymentu (proces główny Pythona oraz ewentualne procesy "
                 "potomne/workery, np. `joblib`/`loky`/`multiprocessing`).\n")
        L.append("| PID | Rola | Proces | Czas aktywności | CPU [s] | Śr. rdzenie | CPU śr. / szczyt | RAM śr. / szczyt | GPU szczyt | Wątki max | I/O (odczyt / zapis) |")
        L.append("|---|---|---|---|---|---|---|---|---|---|---|")
        for p in res["processes"]:
            cores_str = "—" if p["avg_cores"] is None else f"{p['avg_cores']:.2f}"
            L.append(
                f"| `{p['pid']}` | {p['role']} | `{p['name']}` | {fmt_dur(p['wall_s'])} ({fmt_pct(p['wall_pct'], 1)}) | "
                f"{p['cpu_s']:.2f} | {cores_str} | "
                f"{fmt_pct(p['cpu_mean_pct'])} / {fmt_pct(p['cpu_peak_pct'])} | "
                f"{fmt_bytes(p['ram_mean_bytes'])} / {fmt_bytes(p['ram_peak_bytes'])} | "
                f"{fmt_pct(p.get('gpu_util_peak_pct'))} | {p.get('threads_max') or '—'} | "
                f"{fmt_bytes(p.get('io_read_bytes'))} / {fmt_bytes(p.get('io_write_bytes'))} |"
            )
        L.append("")

    if res["sections"]:
        L.append("## Czas i zasoby per sekcja kodu\n")
        L.append("Sekcje wyznaczono automatycznie z komentarzy w skrypcie (w kolejności w pliku). "
                 "RAM = szczyt w sekcji, CPU = średnia (% jednego rdzenia), GPU = szczyt.\n")
        L.append("| # | Sekcja | Linie | Czas | % | Wejść | CPU [s] | Rdzenie | RAM szczyt | CPU śr. | GPU szczyt |")
        L.append("|---|---|---|---|---|---|---|---|---|---|---|")
        for s in res["sections"]:
            if not s["executed"]:
                continue
            lines = f"{s['start_line']}–{s['end_line']}" if s["start_line"] else ""
            idx = "" if s["index"] is None else s["index"]
            title = s["title"] if not s["file"] or s["file"] == Path(exp["script"] or "").name \
                else f"{s['file']}: {s['title']}"
            L.append(f"| {idx} | {title} | {lines} | {fmt_dur(s['wall_s'])} | {fmt_pct(s['wall_pct'], 1)} | "
                     f"{s['entries'] if s['entries'] is not None else ''} | {s['cpu_s']:.2f} | "
                     f"{'—' if s['avg_cores'] is None else f'{s[chr(97)+chr(118)+chr(103)+chr(95)+chr(99)+chr(111)+chr(114)+chr(101)+chr(115)]:.2f}'} | "
                     + " | ".join(_res_cols(s)) + " |")
        skipped = [s for s in res["sections"] if not s["executed"]]
        if skipped:
            L.append("\nNiewykonane sekcje: " + ", ".join(f"„{s['title']}”" for s in skipped))
        L.append("")

    if res["lines"]:
        L.append("## Najbardziej czasochłonne linie (top 15)\n")
        L.append("| Linia | Kod | Czas | % | Wykonań | RAM szczyt | CPU śr. |")
        L.append("|---|---|---|---|---|---|---|")
        for r in res["lines"][:15]:
            code = r["code"].replace("|", "\\|")
            L.append(f"| {r['file']}:{r['line']} | `{code[:70]}` | {fmt_dur(r['wall_s'])} | "
                     f"{fmt_pct(r['wall_pct'], 1)} | {r['hits']}{' ⚡' if r['hot_disabled'] else ''} | "
                     f"{fmt_bytes(r['ram_peak_bytes'])} | {fmt_pct(r['cpu_mean_pct'])} |")
        L.append("")

    if res["stages"]:
        L.append("## Jawne etapy (`stage()`)\n")
        L.append("| Etap | Wywołań | Czas łącznie | Średnio | Min / max | % | RAM szczyt | CPU śr. | GPU szczyt |")
        L.append("|---|---|---|---|---|---|---|---|---|")
        for s in res["stages"]:
            name = "&nbsp;&nbsp;" * s["depth"] + s["stage"].split("/")[-1]
            L.append(f"| {name} | {s['count']} | {fmt_dur(s['wall_s'])} | {fmt_dur(s['wall_mean_s'])} | "
                     f"{fmt_dur(s['wall_min_s'])} / {fmt_dur(s['wall_max_s'])} | {fmt_pct(s['wall_pct'], 1)} | "
                     + " | ".join(_res_cols(s)) + " |")
        L.append("")

    if "resources.png" in res.get("files", {}):
        L.append("## Zasoby w czasie\n\n![Zasoby w czasie](resources.png)\n")

    L.append("## Środowisko\n")
    gpu_names = ", ".join(a.get("name", "?") for a in env.get("display_adapters", []) or []) or "—"
    L.append("| | |\n|---|---|")
    for a, b in [("Komputer", env.get("hostname")), ("System", env.get("os")),
                 ("CPU", f"{env.get('cpu_model')} — {env.get('cpu_physical_cores')} rdz. fiz. / "
                         f"{env.get('cpu_logical_cores')} log."),
                 ("RAM", fmt_bytes(env.get("ram_total_bytes"))), ("Karty graficzne", gpu_names),
                 ("Backend GPU", (env.get("gpu") or {}).get("backend")), ("Python", env.get("python"))]:
        L.append(f"| {a} | {b} |")
    pk = env.get("packages") or {}
    if pk:
        L.append("\n**Pakiety użyte przez eksperyment:** " + ", ".join(f"{k} {v}" for k, v in sorted(pk.items())))
    L.append("")

    L.append("## Metodyka i uwagi\n")
    L.append(f"- Próbkowanie zasobów co {st['sampling_interval_s']} s ({st['sampler_mode']}: "
             f"{'osobny proces — niezależny od GIL, nie obciąża eksperymentu' if st['sampler_mode'] == 'process' else 'wątek w procesie eksperymentu'}). "
             "RAM/CPU obejmują proces eksperymentu i wszystkie jego procesy potomne.")
    L.append(f"- Czas sekcji/linii mierzony dokładnie (zdarzenia wykonania linii, backend `{st['trace_backend']}`); "
             "czas spędzony w bibliotekach przypisywany jest linii skryptu, która je wywołała.")
    L.append("- Szczyt RAM w sekcji uwzględnia high-water mark procesu, więc krótkie skoki pamięci między "
             "próbkami nie są gubione. Średnie CPU/GPU w sekcjach krótszych niż interwał mogą być niedostępne (—).")
    for n in res["notes"]:
        L.append(f"- {n}")
    L.append("")
    if res.get("files"):
        L.append("## Pliki\n")
        L += [f"- `{k}` — {v}" for k, v in res["files"].items()]
    return "\n".join(L) + "\n"


def print_console_summary(res: dict, run_dir) -> None:
    tot = res["totals"]
    bar = "=" * 78
    print(f"\n{bar}\n[pomiar] {res['experiment']['name']} — status: {res['experiment']['status']}")
    print(f"  czas: {fmt_dur(tot['wall_s'])} | CPU: {fmt_dur(tot['cpu_main_process_s'])} "
          f"(śr. {tot['avg_cores_used'] or 0:.2f} rdzenia) | RAM szczyt: {fmt_bytes(tot['ram_peak_exact_main_bytes'])}"
          f" | GPU szczyt: {fmt_pct(tot['gpu_util_peak_pct'])} | procesy: {len(res.get('processes') or [])}")
    procs = res.get("processes") or []
    if len(procs) > 1:
        print("  podział na procesy (top 5 wg CPU):")
        for p in procs[:5]:
            print(f"    PID {p['pid']:<7} ({p['role'][:7]}): czas {fmt_dur(p['wall_s']):>10}, "
                  f"CPU {p['cpu_s']:>6.2f} s, RAM szczyt {fmt_bytes(p['ram_peak_bytes']):>9}")
    secs = sorted([s for s in res["sections"] if s["executed"]], key=lambda s: s["wall_s"], reverse=True)[:8]
    if secs:
        print("  najdłuższe sekcje:")
        for s in secs:
            print(f"    {fmt_dur(s['wall_s']):>14}  {fmt_pct(s['wall_pct'], 1):>6}  "
                  f"RAM {fmt_bytes(s['ram_peak_bytes']):>9}  {s['title'][:45]}")
    for s in res["stages"][:8]:
        print(f"    [etap] {fmt_dur(s['wall_s']):>14}  x{s['count']:<4} {s['stage'][:50]}")
    print(f"  raport: {Path(run_dir) / 'report.md'}\n{bar}")
