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
    s = sub.add_parser("spectrum", help="print the TBDY 2018 elastic design spectrum")
    s.add_argument("--SS", type=float, required=True); s.add_argument("--S1", type=float, required=True)
    s.add_argument("--site-class", default="ZC"); s.add_argument("--tmax", type=float, default=4.0)
    s.add_argument("--step", type=float, default=0.1); s.set_defaults(func=cmd_spectrum)
    a = p.parse_args(argv)
    try:
        a.func(a)
    except (ValueError, FileNotFoundError, KeyError) as e:
        print(f"error: {e}", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
