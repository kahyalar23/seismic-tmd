"""Command line interface:  seismic-tmd run config.yaml  |  seismic-tmd spectrum ...  |  seismic-tmd modal config.yaml"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import yaml


def _load_cfg(path: str) -> dict:
    return yaml.safe_load(Path(path).read_text(encoding="utf-8"))


def cmd_run(a):
    from .report import run_study
    cfg = _load_cfg(a.config)
    out = Path(a.out or cfg.get("output", "results"))
    R = run_study(cfg, out, base_dir=Path(a.config).resolve().parent)
    t = R["tmd"]["tmd"]
    print(f"Building: {R['building']['name']}  T1 = {R['building']['periods_s'][0]:.3f} s")
    print(f"TMD: m = {t['mass'] / 1e3:.1f} t, k = {t['stiffness'] / 1e3:.0f} kN/m, c = {t['damping'] / 1e3:.1f} kN.s/m, "
          f"stroke = {R['tmd_max_stroke_m']:.2f} m")
    for m in R["metrics_mean_over_records"].values():
        print(f"  {m['label']:<32} {m['without']:>10.4g} -> {m['with']:>10.4g}   ({-m['reduction_pct']:+.1f}%)")
    print(f"Report: {out / 'report.html'}")


def cmd_modal(a):
    from .report import build_building
    b = build_building(_load_cfg(a.config)["building"])
    print(b.summary())


def cmd_inspect(a):
    """Show how a ground-motion file was read, so the user can check it before running a study."""
    from .ground_motion import load, response_spectrum
    kw = {}
    if a.dt:
        kw["dt"] = a.dt
    if a.unit:
        kw["unit"] = a.unit
    if a.component is not None:
        kw["component"] = int(a.component) if a.component.isdigit() else a.component
    for f in a.files:
        gm = load(f, **kw) if not f.lower().endswith(".at2") else load(f)
        sa = response_spectrum(gm, [0.2, 0.5, 1.0, 2.0])["PSA_g"]
        print(f"{gm.name}")
        print(f"  samples {len(gm.acc)}, dt = {gm.dt:g} s, duration {gm.duration:.1f} s")
        print(f"  PGA = {gm.pga_g:.3f} g   Arias = {gm.arias_intensity():.2f} m/s   D5-95 = {gm.significant_duration():.1f} s")
        print("  Sa(5%) [g]:  T=0.2s {:.3f}   0.5s {:.3f}   1.0s {:.3f}   2.0s {:.3f}".format(*sa))
        if gm.pga_g > 3 or gm.pga_g < 1e-4:
            print("  WARNING: unusual PGA - check the unit (--unit g | cm/s2 | m/s2)")


def cmd_esm_events(a):
    from . import esm
    evs = esm.find_events(a.start, a.end, a.min_mag, a.lat, a.lon, a.radius)
    if not evs:
        print("No events found.")
        return
    print(f"{'ESM event id':<24} {'time (UTC)':<20} {'M':>4}  {'lat':>7} {'lon':>7}  name")
    for e in evs:
        print(f"{e.id:<24} {e.time:<20} {e.magnitude:>4.1f}  {e.latitude:>7.3f} {e.longitude:>7.3f}  {e.name}")


def cmd_esm_records(a):
    from . import esm
    recs = esm.select_records(esm.list_records(a.event, a.max_jb, a.max_epi, a.min_vs30, a.max_vs30, a.soil_class,
                                               a.min_pga), 10 ** 6, a.sort)
    print(f"{len(recs)} records\n{'station':<22} {'Rjb km':>7} {'Repi km':>8} {'Vs30':>6} EC8  {'PGA cm/s2':>10}")
    for r in recs:
        pga = r.pga_rotd50 or max(r.pga_u or 0, r.pga_v or 0)
        print(f"{r.key:<22} {r.jb_dist_km if r.jb_dist_km is not None else float('nan'):>7.1f} "
              f"{r.epi_dist_km if r.epi_dist_km is not None else float('nan'):>8.1f} "
              f"{r.vs30 or float('nan'):>6.0f} {r.ec8 or '-':<4} {pga:>10.1f}")


def cmd_esm_download(a):
    from . import esm
    res = esm.fetch_event_records(a.event, a.out, count=a.count, components=a.components, sort_by=a.sort,
                                  max_jb_km=a.max_jb, max_epi_km=a.max_epi, min_vs30=a.min_vs30,
                                  max_vs30=a.max_vs30, soil_class=a.soil_class, min_pga_cm_s2=a.min_pga)
    folder = Path(a.out) / a.event
    print(f"\n{len(res)} records saved in {folder}  (selection.csv, records.yaml, CITATION.txt)")
    if a.template:
        cfg = esm.write_study_config(a.template, res, a.config or f"study_{a.event}.yaml")
        print(f"Study config written: {cfg}\nRun it with:  seismic-tmd run {cfg}")
    print(f"Please cite: {esm.CITATION}")


def _add_record_filters(p):
    p.add_argument("--max-jb", type=float, help="max Joyner-Boore distance to the fault [km]")
    p.add_argument("--max-epi", type=float, help="max epicentral distance [km]")
    p.add_argument("--min-vs30", type=float, help="min Vs30 [m/s] (e.g. 360 for TBDY ZC)")
    p.add_argument("--max-vs30", type=float, help="max Vs30 [m/s] (e.g. 760 for TBDY ZC)")
    p.add_argument("--soil-class", help="EC8 soil class A..E (cannot be combined with Vs30 limits)")
    p.add_argument("--min-pga", type=float, help="min PGA [cm/s2]")
    p.add_argument("--sort", choices=["distance", "pga"], default="distance")


def cmd_spectrum(a):
    from .tbdy import TBDYSpectrum
    s = TBDYSpectrum(a.SS, a.S1, a.site_class)
    print(s.describe())
    for T in np.round(np.arange(0, a.tmax + 1e-9, a.step), 4):
        print(f"{T:6.2f}  {s.Sae(T):.4f}")


def main(argv=None):
    p = argparse.ArgumentParser(prog="seismic-tmd", description="Earthquake response and tuned mass damper design")
    sub = p.add_subparsers(dest="cmd", required=True)
    r = sub.add_parser("run", help="full study from a YAML config -> HTML report")
    r.add_argument("config"); r.add_argument("-o", "--out")
    r.set_defaults(func=cmd_run)
    m = sub.add_parser("modal", help="print periods and modal mass of the building in a config")
    m.add_argument("config"); m.set_defaults(func=cmd_modal)
    i = sub.add_parser("inspect", help="check how earthquake record files are read (dt, PGA, spectrum)")
    i.add_argument("files", nargs="+")
    i.add_argument("--component", help="NS, EW, UD or a column index (multi-column files)")
    i.add_argument("--unit", help="g | cm/s2 | m/s2 (default: from the header)")
    i.add_argument("--dt", type=float, help="sampling interval [s] if not in the file")
    i.set_defaults(func=cmd_inspect)
    e = sub.add_parser("esm", help="find and download real records from the ESM database (esm-db.eu)")
    esub = e.add_subparsers(dest="esm_cmd", required=True)
    ev = esub.add_parser("events", help="list earthquakes")
    ev.add_argument("--start", required=True, help="YYYY-MM-DD")
    ev.add_argument("--end", required=True, help="YYYY-MM-DD")
    ev.add_argument("--min-mag", type=float, default=5.0)
    ev.add_argument("--lat", type=float)
    ev.add_argument("--lon", type=float)
    ev.add_argument("--radius", type=float, help="search radius around lat/lon [degrees]")
    ev.set_defaults(func=cmd_esm_events)
    er = esub.add_parser("records", help="list the records of an event (no download)")
    er.add_argument("event", help="ESM event id, e.g. INT-20230206_0000008")
    _add_record_filters(er)
    er.set_defaults(func=cmd_esm_records)
    ed = esub.add_parser("download", help="select, download and check records of an event")
    ed.add_argument("event", help="ESM event id, e.g. INT-20230206_0000008")
    ed.add_argument("--count", type=int, default=11, help="number of stations (TBDY 2018: at least 11)")
    ed.add_argument("--components", choices=["stronger", "both"], default="stronger",
                    help="one (stronger) horizontal per station, or both horizontals")
    ed.add_argument("--out", default="records", help="download folder")
    ed.add_argument("--template", help="study YAML to copy building/site/TMD from")
    ed.add_argument("--config", help="where to write the new study YAML (with --template)")
    _add_record_filters(ed)
    ed.set_defaults(func=cmd_esm_download)
    s = sub.add_parser("spectrum", help="print the TBDY 2018 elastic design spectrum")
    s.add_argument("--SS", type=float, required=True); s.add_argument("--S1", type=float, required=True)
    s.add_argument("--site-class", default="ZC"); s.add_argument("--tmax", type=float, default=4.0)
    s.add_argument("--step", type=float, default=0.1); s.set_defaults(func=cmd_spectrum)
    a = p.parse_args(argv)
    try:
        a.func(a)
    except Exception as e:  # noqa: BLE001 - show a short message instead of a traceback
        if type(e).__name__ not in ("ValueError", "FileNotFoundError", "KeyError", "ESMError"):
            raise
        print(f"error: {e}", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
