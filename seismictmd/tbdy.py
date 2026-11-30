"""Turkish Building Earthquake Code 2018 (TBDY 2018) horizontal elastic design spectrum, §2.3.

Inputs SS and S1 (map spectral accelerations for the site and earthquake level, e.g. DD-2 with a
475-year return period) are obtained from AFAD's interactive hazard map: https://tdth.afad.gov.tr
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np

# Local site coefficients, TBDY 2018 Table 2.1 (Fs) and Table 2.2 (F1).
_SS_GRID = [0.25, 0.50, 0.75, 1.00, 1.25, 1.50]
_S1_GRID = [0.10, 0.20, 0.30, 0.40, 0.50, 0.60]
_FS = {
    "ZA": [0.8, 0.8, 0.8, 0.8, 0.8, 0.8],
    "ZB": [0.9, 0.9, 0.9, 0.9, 0.9, 0.9],
    "ZC": [1.3, 1.3, 1.2, 1.2, 1.2, 1.2],
    "ZD": [1.6, 1.4, 1.2, 1.1, 1.0, 1.0],
    "ZE": [2.4, 1.7, 1.3, 1.1, 0.9, 0.8],
}
_F1 = {
    "ZA": [0.8, 0.8, 0.8, 0.8, 0.8, 0.8],
    "ZB": [0.8, 0.8, 0.8, 0.8, 0.8, 0.8],
    "ZC": [1.5, 1.5, 1.5, 1.5, 1.5, 1.4],
    "ZD": [2.4, 2.2, 2.0, 1.9, 1.8, 1.7],
    "ZE": [4.2, 3.3, 2.8, 2.4, 2.2, 2.0],
}


def site_coefficients(SS: float, S1: float, site_class: str) -> tuple[float, float]:
    """Fs and F1 with linear interpolation (values outside the grid are clamped)."""
    sc = site_class.upper()
    if sc == "ZF":
        raise ValueError("Site class ZF requires a site-specific hazard study (TBDY 2018 §16.5)")
    if sc not in _FS:
        raise ValueError(f"site class must be one of ZA..ZE, got {site_class!r}")
    return float(np.interp(SS, _SS_GRID, _FS[sc])), float(np.interp(S1, _S1_GRID, _F1[sc]))


@dataclass
class TBDYSpectrum:
    SS: float
    S1: float
    site_class: str = "ZC"
    TL: float = 6.0

    def __post_init__(self):
        self.Fs, self.F1 = site_coefficients(self.SS, self.S1, self.site_class)
        self.SDS = self.SS * self.Fs
        self.SD1 = self.S1 * self.F1
        self.TA = 0.2 * self.SD1 / self.SDS
        self.TB = self.SD1 / self.SDS

    def Sae(self, T):
        """Elastic design spectral acceleration [g] for period(s) T [s], TBDY 2018 Eq. 2.2."""
        T = np.asarray(T, dtype=float)
        out = np.where(
            T <= self.TA, (0.4 + 0.6 * T / self.TA) * self.SDS,
            np.where(T <= self.TB, self.SDS,
                     np.where(T <= self.TL, self.SD1 / np.maximum(T, 1e-9), self.SD1 * self.TL / np.maximum(T, 1e-9) ** 2)))
        return float(out) if out.ndim == 0 else out

    __call__ = Sae

    def describe(self) -> str:
        return (f"TBDY 2018 spectrum: SS={self.SS:.3f} S1={self.S1:.3f} site {self.site_class} -> "
                f"Fs={self.Fs:.2f} F1={self.F1:.2f}, SDS={self.SDS:.3f} g, SD1={self.SD1:.3f} g, "
                f"TA={self.TA:.3f} s, TB={self.TB:.3f} s, TL={self.TL:.1f} s")
