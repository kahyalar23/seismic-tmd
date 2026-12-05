"""Run a complete study from a config dict and write figures, JSON results and a self-contained HTML report."""
from __future__ import annotations

import base64
import datetime as dt
import html
import io
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

from . import __version__  # noqa: E402
from .dynamics import LinearSystem, frf, peak_summary, response_spectrum_analysis, time_history  # noqa: E402
from .ground_motion import G, load, response_spectrum, scale_to_target, synthetic  # noqa: E402
from .structure import ShearBuilding  # noqa: E402
from .tbdy import TBDYSpectrum  # noqa: E402
from .tmd import attach, design, detuning_study  # noqa: E402

C_BARE, C_TMD, C_TGT = "#9aa0a6", "#c8102e", "#1a73e8"
plt.rcParams.update({"figure.dpi": 110, "axes.grid": True, "grid.alpha": 0.3, "axes.spines.top": False,
                     "axes.spines.right": False, "font.size": 9})


# ------------------------------------------------------------------------------------------ config -> objects

def build_building(cfg: dict) -> ShearBuilding:
    t = cfg.get("type", "frame")
    z = cfg.get("damping_ratio", 0.05)
    name = cfg.get("name", "Building")
    if t == "frame":
        return ShearBuilding.from_frame(cfg["n_stories"], cfg["story_height"], cfg["floor_area"], cfg["columns"],
                                        E=cfg.get("E_GPa", 30) * 1e9, unit_weight=cfg.get("unit_weight_kN_m2", 12),
                                        cracked_factor=cfg.get("cracked_factor", 0.7), damping_ratio=z,
                                        first_story_height=cfg.get("first_story_height"), name=name)
    if t == "uniform":
        return ShearBuilding.uniform(cfg["n_stories"], cfg["mass_t"] * 1e3, cfg["stiffness_kN_m"] * 1e3, z,
                                     cfg.get("story_height", 3.0), name)
    if t == "explicit":
        return ShearBuilding(np.array(cfg["masses_t"]) * 1e3, np.array(cfg["stiffness_kN_m"]) * 1e3, z,
                             cfg.get("heights"), name)
    raise ValueError(f"unknown building type {t!r} (frame | uniform | explicit)")


def build_records(items: list, base_dir: Path):
    out = []
    for it in items:
        if "synthetic" in it:
            out.append(synthetic(**it["synthetic"]))
        else:
            p = Path(it["file"])
            if not p.is_absolute():
                p = base_dir / p
            kw = {k: it[k] for k in ("unit", "dt", "column", "component") if k in it}
            gm = load(p, **kw)
            if it.get("name"):
                gm.name = it["name"]
            out.append(gm)
    if not out:
        raise ValueError("at least one ground-motion record is required")
    return out


# ------------------------------------------------------------------------------------------ helpers

def _fig_to_b64(fig) -> str:
    buf = io.BytesIO()
    fig.savefig(buf, format="png", bbox_inches="tight")
    plt.close(fig)
    return base64.b64encode(buf.getvalue()).decode()


def _pct(a, b):
    return 100 * (1 - b / a) if a else 0.0


# ------------------------------------------------------------------------------------------ main study

def run_study(cfg: dict, out_dir: str | Path, base_dir: str | Path = ".") -> dict:
    out_dir = Path(out_dir)
    (out_dir / "figures").mkdir(parents=True, exist_ok=True)
    b = build_building(cfg["building"])
    mr = b.modal()
    T1 = float(mr.periods[0])
    site = cfg.get("site")
    spec = TBDYSpectrum(site["SS"], site["S1"], site.get("site_class", "ZC"), site.get("TL", 6.0)) if site else None

    records = build_records(cfg.get("records", [{"synthetic": {"pga_g": 0.3}}]), Path(base_dir))
    sc = cfg.get("scaling", {})
    scale_factors = []
    if spec and sc.get("enabled", True):
        scaled = []
        for gm in records:
            g2, f = scale_to_target(gm, spec, T1, ratio=sc.get("ratio", 1.0))
            g2.name = gm.name
            scaled.append(g2)
            scale_factors.append(f)
        records = scaled

    tcfg = cfg.get("tmd", {})
    tmd, tmd_info = design(b, tcfg.get("mass_ratio", 0.02), tcfg.get("mode", 1) - 1, tcfg.get("floor", -1),
                           tcfg.get("method", "optimize"))
    s0 = LinearSystem.from_building(b)
    s1 = attach(s0, tmd)

    # time histories
    th = []
    for gm in records:
        r0, r1 = time_history(s0, gm), time_history(s1, gm)
        th.append((gm, r0, r1, peak_summary(r0, s0, b.heights), peak_summary(r1, s1, b.heights)))

    def mean_of(key, idx):
        return float(np.mean([x[idx][key] for x in th]))

    metrics = {}
    for key, label in [("roof_disp_peak_m", "Peak roof displacement [m]"), ("roof_disp_rms_m", "RMS roof displacement [m]"),
                       ("max_drift_ratio", "Max storey drift ratio [-]"), ("roof_acc_peak_g", "Peak roof acceleration [g]"),
                       ("base_shear_peak_kN", "Peak base shear [kN]")]:
        a, c = mean_of(key, 3), mean_of(key, 4)
        metrics[key] = {"label": label, "without": a, "with": c, "reduction_pct": _pct(a, c)}
    stroke = max(x[4]["tmd_stroke_peak_m"] for x in th)

    rsa = response_spectrum_analysis(b, spec, R=cfg.get("R", 1.0)) if spec else None
    det = detuning_study(b, tmd)

    # ------------------------------------------------------------------ figures
    figs = {}
    fig, ax = plt.subplots(1, min(3, b.n), figsize=(7, 3.2), sharey=True)
    ax = np.atleast_1d(ax)
    z = np.concatenate([[0], b.elevations])
    for j, a in enumerate(ax):
        phi = np.concatenate([[0], mr.shapes[:, j] / np.max(np.abs(mr.shapes[:, j]))])
        a.plot(phi, z, "o-", color=C_TGT, ms=3)
        a.axvline(0, color="k", lw=0.6)
        a.set_title(f"Mode {j + 1}: T = {mr.periods[j]:.2f} s")
        a.set_xlim(-1.2, 1.2)
    ax[0].set_ylabel("Height [m]")
    figs["modes"] = fig

    Ts = np.linspace(0.02, 4, 160)
    fig, a = plt.subplots(figsize=(7, 3.4))
    for gm in records:
        a.plot(Ts, response_spectrum(gm, Ts)["PSA_g"], lw=0.8, alpha=0.6, label=gm.name)
    if spec:
        a.plot(Ts, spec.Sae(Ts), color="k", lw=2, label="TBDY 2018 design spectrum")
    a.axvspan(0.2 * T1, 1.5 * T1, color=C_TGT, alpha=0.08, label="Scaling band 0.2T1-1.5T1")
    a.axvline(T1, color=C_TGT, ls="--", lw=1)
    a.set_xlabel("Period T [s]"); a.set_ylabel("Spectral acceleration [g]"); a.legend(fontsize=7)
    figs["spectra"] = fig

    gm, r0, r1, *_ = th[0]
    fig, a = plt.subplots(figsize=(7, 3.2))
    a.plot(gm.time, r0["u"][b.n - 1] * 100, color=C_BARE, lw=0.8, label="Without TMD")
    a.plot(gm.time, r1["u"][b.n - 1] * 100, color=C_TMD, lw=0.8, label="With TMD")
    a.set_xlabel("Time [s]"); a.set_ylabel("Roof displacement [cm]"); a.set_title(gm.name); a.legend()
    figs["roof_history"] = fig

    ws = mr.omega[0]
    w = np.linspace(0.05 * ws, 3 * ws, 800)
    fig, a = plt.subplots(figsize=(7, 3.2))
    a.plot(w / 2 / np.pi, np.abs(frf(s0, w)) * G * 100, color=C_BARE, label="Without TMD")
    a.plot(w / 2 / np.pi, np.abs(frf(s1, w)) * G * 100, color=C_TMD, label="With TMD")
    a.set_xlabel("Frequency [Hz]"); a.set_ylabel("Roof displacement per 1 g [cm]"); a.legend()
    a.set_title("Frequency response (transfer function)")
    figs["frf"] = fig

    fig, (a1, a2) = plt.subplots(1, 2, figsize=(7, 3.6), sharey=True)
    zf = b.elevations
    for idx, col, lab in ((3, C_BARE, "Without TMD"), (4, C_TMD, "With TMD")):
        d = np.mean([x[idx]["floor_disp_peak_m"] for x in th], axis=0) * 100
        dr = np.mean([x[idx]["drift_ratio_peak"] for x in th], axis=0) * 100
        a1.plot(np.concatenate([[0], d]), np.concatenate([[0], zf]), "o-", ms=3, color=col, label=lab)
        a2.step(np.concatenate([dr, [dr[-1]]]), np.concatenate([[0], zf]), where="post", color=col, label=lab)
    a1.set_xlabel("Peak floor displacement [cm]"); a1.set_ylabel("Height [m]")
    a2.set_xlabel("Peak storey drift ratio [%]"); a1.legend(fontsize=7)
    figs["profiles"] = fig

    fig, a = plt.subplots(figsize=(7, 3))
    a.plot(det["stiffness_change"] * 100, det["reduction"] * 100, "o-", color=C_TMD, ms=3)
    a.set_xlabel("Real stiffness vs model [%]"); a.set_ylabel("Peak response reduction [%]")
    a.set_title("Robustness: TMD performance if the model is wrong")
    figs["detuning"] = fig

    imgs = {}
    for k, f in figs.items():
        f.savefig(out_dir / "figures" / f"{k}.png", bbox_inches="tight")
        imgs[k] = _fig_to_b64(f)

    results = {
        "generated": dt.datetime.now().isoformat(timespec="seconds"), "version": __version__,
        "building": {"name": b.name, "stories": b.n, "height_m": float(b.elevations[-1]),
                     "total_mass_t": b.total_mass / 1e3, "damping_ratio": b.damping_ratio,
                     "periods_s": mr.periods[:6].tolist(), "eff_mass_ratio": mr.mass_ratio[:6].tolist()},
        "spectrum": spec.__dict__ if spec else None,
        "records": [{"name": g.name, "pga_g": g.pga_g, "duration_s": g.duration,
                     "scale_factor": (scale_factors[i] if scale_factors else 1.0)} for i, g in enumerate(records)],
        "tmd": tmd_info, "tmd_max_stroke_m": stroke, "metrics_mean_over_records": metrics,
        "response_spectrum_analysis": ({k: (v.tolist() if isinstance(v, np.ndarray) else v) for k, v in rsa.items()} if rsa else None),
        "detuning": {k: v.tolist() for k, v in det.items()},
        "per_record": [{"record": x[0].name, "without": {k: v for k, v in x[3].items() if not isinstance(v, list)},
                        "with": {k: v for k, v in x[4].items() if not isinstance(v, list)}} for x in th],
    }
    (out_dir / "results.json").write_text(json.dumps(results, indent=2, default=float))
    (out_dir / "report.html").write_text(_html(results, imgs, b, spec, tmd))
    return results


# ------------------------------------------------------------------------------------------ HTML

def _html(R: dict, img: dict, b: ShearBuilding, spec, tmd) -> str:
    e = html.escape
    t = R["tmd"]["tmd"]
    rows = "".join(f"<tr><td>{e(m['label'])}</td><td>{m['without']:.4g}</td><td>{m['with']:.4g}</td>"
                   f"<td class='{'good' if m['reduction_pct'] > 0 else 'bad'}'>{m['reduction_pct']:+.1f}%</td></tr>"
                   for m in R["metrics_mean_over_records"].values())
    modes = "".join(f"<tr><td>{i + 1}</td><td>{T:.3f}</td><td>{1 / T:.3f}</td><td>{m:.1%}</td></tr>"
                    for i, (T, m) in enumerate(zip(R["building"]["periods_s"], R["building"]["eff_mass_ratio"])))
    recs = "".join(f"<tr><td>{e(r['name'])}</td><td>{r['pga_g']:.3f}</td><td>{r['duration_s']:.1f}</td><td>{r['scale_factor']:.2f}</td></tr>"
                   for r in R["records"])
    rsa = R["response_spectrum_analysis"]
    rsa_html = ""
    if rsa:
        rsa_html = (f"<h2>Response spectrum analysis (TBDY 2018, CQC, R = 1)</h2><p>{e(spec.describe())}</p>"
                    f"<p>Elastic base shear <b>{rsa['base_shear_kN']:,.0f} kN</b> (coefficient {rsa['base_shear_coeff']:.3f}), "
                    f"max storey drift ratio <b>{max(rsa['drift_ratio']) * 100:.2f}%</b>.</p>")
    warn = ""
    if R["tmd_max_stroke_m"] > 0.5:
        warn = (f"<p class='warn'>Max TMD stroke is {R['tmd_max_stroke_m']:.2f} m. Provide this rattle space or add "
                "end-stops / increase TMD damping; large strokes are common for seismic TMDs.</p>")
    return f"""<!DOCTYPE html><html lang="en"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1">
<title>TMD study - {e(b.name)}</title><style>
body{{font:14px/1.5 -apple-system,Segoe UI,Roboto,Arial,sans-serif;max-width:900px;margin:24px auto;padding:0 16px;color:#1b1e23}}
h1{{font-size:24px;margin-bottom:0}}h2{{font-size:17px;border-bottom:1px solid #ddd;padding-bottom:4px;margin-top:28px}}
table{{border-collapse:collapse;width:100%;margin:8px 0}}td,th{{border-bottom:1px solid #eee;padding:5px 8px;text-align:left}}th{{background:#f5f5f5}}
.good{{color:#137333;font-weight:600}}.bad{{color:#b3261e;font-weight:600}}.warn{{background:#fef7e0;padding:8px;border-radius:6px}}
.kpi{{display:grid;grid-template-columns:repeat(auto-fit,minmax(150px,1fr));gap:10px}}.kpi div{{border:1px solid #e3e3e3;border-radius:10px;padding:10px}}
.kpi b{{display:block;font-size:20px}}img{{max-width:100%}}.muted{{color:#666;font-size:12px}}</style></head><body>
<h1>Tuned mass damper study: {e(b.name)}</h1><p class="muted">seismic-tmd v{e(R['version'])} · generated {e(R['generated'])}</p>
<div class="kpi"><div>Fundamental period<b>{R['building']['periods_s'][0]:.2f} s</b></div>
<div>TMD mass<b>{t['mass'] / 1e3:,.1f} t</b>{R['tmd']['mass_fraction_of_building']:.1%} of building</div>
<div>Roof displacement<b class="good">{-R['metrics_mean_over_records']['roof_disp_peak_m']['reduction_pct']:+.0f}%</b>peak, mean of records</div>
<div>RMS roof displacement<b class="good">{-R['metrics_mean_over_records']['roof_disp_rms_m']['reduction_pct']:+.0f}%</b>vibration energy</div></div>
<h2>Building</h2><p>{b.n} storeys, height {R['building']['height_m']:.1f} m, seismic mass {R['building']['total_mass_t']:,.0f} t, damping {b.damping_ratio:.0%}.</p>
<table><tr><th>Mode</th><th>Period [s]</th><th>Frequency [Hz]</th><th>Effective mass</th></tr>{modes}</table>
<img src="data:image/png;base64,{img['modes']}">
<h2>Ground motions</h2><table><tr><th>Record</th><th>PGA [g] (scaled)</th><th>Duration [s]</th><th>Scale factor</th></tr>{recs}</table>
<img src="data:image/png;base64,{img['spectra']}">
{rsa_html}
<h2>TMD design ({e(R['tmd']['method'])})</h2><table>
<tr><td>Mass</td><td><b>{t['mass'] / 1e3:,.2f} t</b> (μ = {R['tmd']['mass_ratio']:.3f} of generalised modal mass {R['tmd']['generalized_mass_kg'] / 1e3:,.0f} t)</td></tr>
<tr><td>Spring stiffness</td><td><b>{t['stiffness'] / 1e3:,.1f} kN/m</b></td></tr>
<tr><td>Damper coefficient</td><td><b>{t['damping'] / 1e3:,.1f} kN·s/m</b> (ζ = {t['zeta']:.3f})</td></tr>
<tr><td>Tuned period / frequency</td><td>{t['period_s']:.3f} s / {t['freq_hz']:.3f} Hz (ratio {R['tmd']['freq_ratio']:.3f})</td></tr>
<tr><td>Pendulum length (if built as pendulum)</td><td>{t['pendulum_length_m']:.2f} m</td></tr>
<tr><td>Block size</td><td>{t['steel_volume_m3']:.1f} m³ steel or {t['concrete_volume_m3']:.1f} m³ concrete</td></tr>
<tr><td>Max stroke (relative to floor)</td><td>{R['tmd_max_stroke_m']:.3f} m</td></tr></table>{warn}
<h2>Performance (mean over {len(R['records'])} record(s))</h2>
<table><tr><th>Quantity</th><th>Without TMD</th><th>With TMD</th><th>Reduction</th></tr>{rows}</table>
<img src="data:image/png;base64,{img['roof_history']}"><img src="data:image/png;base64,{img['frf']}">
<img src="data:image/png;base64,{img['profiles']}"><img src="data:image/png;base64,{img['detuning']}">
<h2>Limitations</h2><ul><li>Linear-elastic shear-building model; structural yielding, soil-structure interaction and torsion are not modelled.</li>
<li>TMDs are most effective for long-duration, narrow-band shaking and wind; impulsive near-fault records benefit less.</li>
<li>This is a preliminary design tool. Final design must be verified by a licensed structural engineer per TBDY 2018.</li></ul>
</body></html>"""
