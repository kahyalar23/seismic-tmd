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
