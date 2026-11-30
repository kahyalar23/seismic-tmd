"""Earthquake ground-motion records: reading, synthesising, response spectra and scaling."""
from __future__ import annotations

import re
from dataclasses import dataclass
from pathlib import Path

import numpy as np
from scipy.linalg import expm

G = 9.80665
_UNITS = {"g": G, "m/s2": 1.0, "m/s^2": 1.0, "cm/s2": 0.01, "cm/s^2": 0.01, "gal": 0.01, "mm/s2": 1e-3}


@dataclass
class GroundMotion:
    """Ground acceleration history. `acc` is stored in m/s^2."""

    dt: float
    acc: np.ndarray
    name: str = "record"

    def __post_init__(self):
        self.acc = np.asarray(self.acc, dtype=float)
        if self.dt <= 0 or self.acc.ndim != 1 or len(self.acc) < 2:
            raise ValueError("record needs dt > 0 and at least two samples")

    @property
    def time(self) -> np.ndarray:
        return np.arange(len(self.acc)) * self.dt

    @property
    def duration(self) -> float:
        return (len(self.acc) - 1) * self.dt

    @property
    def pga(self) -> float:
        """Peak ground acceleration [m/s^2]."""
        return float(np.max(np.abs(self.acc)))

    @property
    def pga_g(self) -> float:
        return self.pga / G

    def scaled(self, factor: float) -> "GroundMotion":
        return GroundMotion(self.dt, self.acc * factor, f"{self.name} x{factor:.2f}")

    def arias_intensity(self) -> float:
        """Arias intensity [m/s]."""
        return float(np.pi / (2 * G) * np.trapezoid(self.acc ** 2, dx=self.dt))

    def significant_duration(self, lo: float = 0.05, hi: float = 0.95) -> float:
        """Time between lo and hi fractions of Arias intensity (D5-95) [s]."""
        cum = np.cumsum(self.acc ** 2)
        cum /= cum[-1]
        return float((np.searchsorted(cum, hi) - np.searchsorted(cum, lo)) * self.dt)

    def spectrum(self, periods: np.ndarray, damping: float = 0.05) -> dict:
        return response_spectrum(self, periods, damping)


# ---------------------------------------------------------------------------------------- readers

def read_peer_at2(path: str | Path) -> GroundMotion:
    """Read a PEER NGA `.AT2` file (acceleration in g)."""
    lines = Path(path).read_text(errors="replace").splitlines()
    dt = npts = None
    for i, line in enumerate(lines[:10]):
        m_n = re.search(r"NPTS\s*=?\s*(\d+)", line, re.I)
        m_d = re.search(r"DT\s*=?\s*([0-9.Ee+-]+)", line, re.I)
        if m_n and m_d:
            npts, dt, start = int(m_n.group(1)), float(m_d.group(1)), i + 1
            break
    if dt is None:  # older format: "  5590   .0100   NPTS, DT"
        for i, line in enumerate(lines[:10]):
            parts = line.split()
            if len(parts) >= 2 and "NPTS" in line.upper():
                npts, dt, start = int(float(parts[0])), float(parts[1]), i + 1
                break
    if dt is None:
        raise ValueError(f"{path}: NPTS/DT header not found")
    values = np.array(" ".join(lines[start:]).split(), dtype=float)[:npts]
    return GroundMotion(dt, values * G, Path(path).stem)


def read_text(path: str | Path, unit: str = "auto", dt: float | None = None, column: int | None = None,
              skip_header: int | None = None) -> GroundMotion:
    """Read a plain-text / CSV / AFAD (ESM-style ASCII) record.

    - One column: acceleration values; `dt` must be given or found in the header
      (`SAMPLING_INTERVAL_S: 0.01` as in AFAD/ESM files, or `dt=0.01`).
    - Two or more columns: first column is time, `column` (default 1) is acceleration.
    `unit`: 'g', 'm/s2', 'cm/s2' / 'gal'; 'auto' reads `UNITS:` from the header, else assumes cm/s2
    when PGA > 5 and g otherwise.
    """
    text = Path(path).read_text(errors="replace")
    header_unit = None
    m = re.search(r"UNITS?\s*[:=]\s*([A-Za-z/^0-9*]+)", text)
    if m:
        header_unit = m.group(1).lower().replace("*", "")
    if dt is None:
        m = re.search(r"(?:SAMPLING_INTERVAL_S|\bDT\b|\bdt\b)\s*[:=]\s*([0-9.Ee+-]+)", text)
        if m:
            dt = float(m.group(1))
    rows = []
    for k, line in enumerate(text.splitlines()):
        if skip_header is not None and k < skip_header:
            continue
        parts = re.split(r"[,\s;]+", line.strip())
        try:
            rows.append([float(p) for p in parts if p])
        except ValueError:
            continue  # header / comment
    rows = [r for r in rows if r]
    width = max(len(r) for r in rows)
    if width == 1 or all(len(r) == 1 for r in rows):
        acc = np.array([r[0] for r in rows])
        if dt is None:
            raise ValueError("single-column file: pass dt=... (sampling interval in seconds)")
    else:
        rows = [r for r in rows if len(r) >= 2]
        arr = np.array([r[:width] if len(r) >= width else r + [np.nan] * (width - len(r)) for r in rows])
        t, acc = arr[:, 0], arr[:, column or 1]
        dt = dt or float(np.median(np.diff(t)))
    u = unit if unit != "auto" else header_unit
    if u is None:
        u = "cm/s2" if np.max(np.abs(acc)) > 5 else "g"
    u = u.replace("sec", "s")
    if u not in _UNITS:
        raise ValueError(f"unknown unit '{u}', use one of {sorted(_UNITS)}")
    return GroundMotion(dt, acc * _UNITS[u], Path(path).stem)


def load(path: str | Path, **kw) -> GroundMotion:
    p = Path(path)
    if p.suffix.lower() == ".at2":
        return read_peer_at2(p)
    return read_text(p, **kw)


# ---------------------------------------------------------------------------------------- synthetic

def synthetic(pga_g: float = 0.3, duration: float = 30.0, dt: float = 0.01, site_freq: float = 2.5,
              site_damping: float = 0.6, seed: int = 0, name: str | None = None) -> GroundMotion:
    """Kanai-Tajimi filtered white noise with a trapezoidal-exponential envelope, scaled to `pga_g`.

    Useful for testing and teaching. For design, use recorded motions (e.g. AFAD TADAS, PEER NGA-West2).
    """
    rng = np.random.default_rng(seed)
    n = int(duration / dt) + 1
    t = np.arange(n) * dt
    w = rng.standard_normal(n)
    wg, zg = 2 * np.pi * site_freq, site_damping
    # filter white noise through the Kanai-Tajimi soil column (exact discretisation)
    A = np.array([[0, 1], [-wg ** 2, -2 * zg * wg]])
    Ad = expm(A * dt)
    x = np.zeros(2)
    out = np.empty(n)
    for i in range(n):
        x = Ad @ x + np.array([0.0, -w[i]]) * dt
        out[i] = -(2 * zg * wg * x[1] + wg ** 2 * x[0])
    t1, t2 = 0.1 * duration, 0.45 * duration
    env = np.where(t < t1, (t / t1) ** 2, np.where(t < t2, 1.0, np.exp(-3 * (t - t2) / (duration - t2))))
    acc = out * env
    acc -= np.linspace(0, 1, n) * acc.mean()  # crude baseline correction
    acc *= pga_g * G / np.max(np.abs(acc))
    return GroundMotion(dt, acc, name or f"Synthetic (PGA {pga_g:.2f} g, seed {seed})")


def harmonic(amplitude_g: float, freq_hz: float, duration: float, dt: float = 0.005) -> GroundMotion:
    t = np.arange(int(duration / dt) + 1) * dt
    return GroundMotion(dt, amplitude_g * G * np.sin(2 * np.pi * freq_hz * t), f"Harmonic {freq_hz} Hz")


# ---------------------------------------------------------------------------------------- spectra

def _sdof_discrete(omega: float, zeta: float, dt: float):
    """Exact state transition of a SDOF for piecewise-linear input (first-order hold)."""
    A = np.array([[0.0, 1.0, 0.0, 0.0],
                  [-omega ** 2, -2 * zeta * omega, -1.0, 0.0],
                  [0.0, 0.0, 0.0, 1.0],
                  [0.0, 0.0, 0.0, 0.0]])
    E = expm(A * dt)
    return E[:2, :2], E[:2, 2], E[:2, 3]


def response_spectrum(gm: GroundMotion, periods, damping: float = 0.05) -> dict:
    """Elastic response spectrum (exact for linearly interpolated ground acceleration).

    Returns dict with periods [s], Sd [m], PSV [m/s], PSA [m/s^2] and PSA_g [g].
    """
    periods = np.atleast_1d(np.asarray(periods, dtype=float))
    ag = gm.acc
    slope = np.diff(ag, append=ag[-1]) / gm.dt
    pos = periods > 0
    P = int(pos.sum())
    Ad = np.empty((P, 2, 2)); g0 = np.empty((P, 2)); g1 = np.empty((P, 2))
    for j, T in enumerate(periods[pos]):
        Ad[j], g0[j], g1[j] = _sdof_discrete(2 * np.pi / T, damping, gm.dt)
    x = np.zeros((P, 2))
    peak = np.zeros(P)
    for k in range(len(ag)):  # vectorised over all periods at once
        x = np.einsum("pij,pj->pi", Ad, x) + g0 * ag[k] + g1 * slope[k]
        np.maximum(peak, np.abs(x[:, 0]), out=peak)
    sd = np.zeros(len(periods))
    sd[pos] = peak
    w = np.where(periods > 0, 2 * np.pi / np.where(periods > 0, periods, 1), 0)
    psa = np.where(periods > 0, w ** 2 * sd, gm.pga)
    return {"periods": periods, "Sd": sd, "PSV": w * sd, "PSA": psa, "PSA_g": psa / G}


def scale_to_target(gm: GroundMotion, target_g, T1: float, band=(0.2, 1.5), ratio: float = 1.0,
                    damping: float = 0.05, n: int = 40):
    """TBDY 2018 §2.5.2-style amplitude scaling.

    Finds the factor so that the record's 5%-damped spectrum is not below `ratio` x target
    anywhere in [band[0]*T1, band[1]*T1]. `target_g` is a callable T -> Sa [g].
    Returns (scaled record, factor).
    """
    Ts = np.linspace(band[0] * T1, band[1] * T1, n)
    sa = response_spectrum(gm, Ts, damping)["PSA_g"]
    target = np.array([target_g(T) for T in Ts])
    factor = float(np.max(ratio * target / np.maximum(sa, 1e-12)))
    return gm.scaled(factor), factor
