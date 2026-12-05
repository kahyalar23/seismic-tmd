"""Earthquake ground-motion records: reading, synthesising, response spectra and scaling."""
from __future__ import annotations

import re
from dataclasses import dataclass
from pathlib import Path

import numpy as np
from scipy.linalg import expm

G = 9.80665
_UNITS = {"g": G, "m/s2": 1.0, "cm/s2": 0.01, "gal": 0.01, "mm/s2": 1e-3}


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


_DT_RE = re.compile(
    r"(?:SAMPLING[_ ]INTERVAL(?:_S)?|SAMPLE[_ ]INTERVAL|\bDT\b)\s*(?:\((?:s|sec)\))?\s*[:=]?\s*"
    r"([0-9]*\.?[0-9]+(?:[Ee][+-]?\d+)?)", re.I)
_FS_RE = re.compile(
    r"(?:SAMPLING[_ ](?:RATE|FREQUENCY)|SAMPLES[_ ]PER[_ ]SECOND)\s*(?:\(hz\))?\s*[:=]?\s*([0-9]*\.?[0-9]+)", re.I)
_COMPONENT_ALIASES = {"NS": ("N-S", "NS", "N_S", "NORTH", "HNN", "N"), "EW": ("E-W", "EW", "E_W", "EAST", "HNE", "E"),
                      "UD": ("U-D", "UD", "U_D", "UP", "VERTICAL", "HNZ", "Z")}


def read_text(path: str | Path, unit: str = "auto", dt: float | None = None, component: int | str = 0,
              column: int | None = None) -> GroundMotion:
    """Read a plain-text / CSV / AFAD / ESM ASCII acceleration record.

    Handles:
    * ESM / new AFAD-TADAS ASCII: header with ``SAMPLING_INTERVAL_S`` and ``UNITS: cm/s^2``, one data column
    * older AFAD ASCII: ``SAMPLE INTERVAL`` header and three columns (N-S, E-W, U-D) in one file
    * CSV / TXT with a time column followed by one or more acceleration columns

    component : which acceleration column to use: index (0 = first) or 'NS' / 'EW' / 'UD'
                (names are matched against the column labels in the header when present)
    column    : raw column index in the file (overrides `component`)
    dt        : sampling interval [s] if the file does not contain it
    unit      : 'g', 'm/s2', 'cm/s2' / 'gal'; 'auto' reads ``UNITS`` from the header, otherwise assumes
                cm/s2 when the peak exceeds 5 and g otherwise.
    """
    text = Path(path).read_text(errors="replace")
    lines = text.splitlines()

    numeric, header = [], []
    for line in lines:
        parts = [p for p in re.split(r"[,\s;]+", line.strip()) if p]
        try:
            numeric.append([float(p) for p in parts])
        except ValueError:
            header.append(line)
            continue
        if not parts:
            numeric.pop()
    if not numeric:
        raise ValueError(f"{path}: no numeric data found")
    head = "\n".join(header)
    m_n = re.search(r"\bNDATA\s*[:=]\s*(\d+)", head)
    if m_n and _DT_RE.search(head):
        # ESM / DYNA 1.2 file: one data vector of NDATA values (possibly several per line)
        flat = np.array([v for r in numeric for v in r], dtype=float)
        n = int(m_n.group(1))
        if len(flat) < n:
            raise ValueError(f"{path}: header says NDATA={n} but only {len(flat)} values were found")
        arr = flat[-n:].reshape(-1, 1)
        width = 1
    else:
        widths = [len(r) for r in numeric]
        width = max(set(widths), key=widths.count)    # most common row length = the data block
        arr = np.array([r for r in numeric if len(r) == width], dtype=float)

    header_unit = None
    m = re.search(r"\bUNITS?\s*[:=]?\s*([A-Za-z]+/[A-Za-z]+\^?2|g|gal)\b", head, re.I)
    if m:
        header_unit = m.group(1).lower().replace("^", "").replace("sec", "s")
    if dt is None:
        m = _DT_RE.search(head)
        if m:
            dt = float(m.group(1))
        else:
            m = _FS_RE.search(head)
            if m and float(m.group(1)) > 0:
                dt = 1.0 / float(m.group(1))

    # Is the first column time? (strictly increasing with a constant step)
    cols = list(range(width))
    if width >= 2 and len(arr) > 2:
        d = np.diff(arr[:, 0])
        if np.all(d > 0) and np.std(d) <= 1e-3 * np.mean(d):
            dt = dt or float(np.mean(d))
            cols = cols[1:]
    if dt is None:
        raise ValueError(f"{path}: sampling interval not found in the header; pass dt=... (seconds)")

    if column is not None:
        idx = column
    elif isinstance(component, str):
        key = component.upper().replace("-", "")
        aliases = _COMPONENT_ALIASES.get(key)
        if aliases is None:
            raise ValueError("component must be an index or one of 'NS', 'EW', 'UD'")
        # look for a header line that names the columns, e.g. "N-S   E-W   U-D"
        idx = None
        for hl in header[::-1]:
            toks = [t.upper() for t in re.split(r"[,\s;|]+", hl.strip()) if t]
            if len(toks) >= len(cols) and any(t in toks for t in aliases):
                pos = next(i for i, t in enumerate(toks) if t in aliases)
                offset = len(toks) - len(cols)  # ignore a leading 'TIME' label
                idx = cols[min(max(pos - offset, 0), len(cols) - 1)]
                break
        if idx is None:
            idx = cols[{"NS": 0, "EW": 1, "UD": 2}[key]] if len(cols) >= 3 else cols[0]
    else:
        if not 0 <= component < len(cols):
            raise ValueError(f"component {component} not available: the file has {len(cols)} acceleration column(s)")
        idx = cols[component]
    acc = arr[:, idx]

    u = unit if unit != "auto" else header_unit
    if u is None:
        u = "cm/s2" if np.max(np.abs(acc)) > 5 else "g"
    u = u.replace("sec", "s").replace("^", "")
    if u not in _UNITS:
        raise ValueError(f"unknown unit '{u}', use one of {sorted(_UNITS)}")
    name = Path(path).stem + (f" [{component}]" if len(cols) > 1 and column is None else "")
    return GroundMotion(dt, acc * _UNITS[u], name)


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
