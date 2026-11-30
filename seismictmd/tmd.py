"""Tuned Mass Damper (TMD) design.

A TMD is a mass on a spring and a damper, placed near the top of a building and tuned to
the building's dominant natural frequency. When the building sways, the TMD moves out of
phase and its damper dissipates energy.
"""
from __future__ import annotations

from dataclasses import dataclass, asdict

import numpy as np
from scipy.optimize import minimize

from .dynamics import LinearSystem, frf
from .ground_motion import G
from .structure import ShearBuilding

STEEL_DENSITY = 7850.0     # kg/m3
CONCRETE_DENSITY = 2400.0  # kg/m3


@dataclass
class TMD:
    mass: float        # [kg]
    stiffness: float   # [N/m]
    damping: float     # [N s/m]
    floor: int = -1    # floor index the TMD is attached to (-1 = roof)

    @property
    def omega(self) -> float:
        return float(np.sqrt(self.stiffness / self.mass))

    @property
    def period(self) -> float:
        return 2 * np.pi / self.omega

    @property
    def zeta(self) -> float:
        return float(self.damping / (2 * self.mass * self.omega))

    @property
    def pendulum_length(self) -> float:
        """Cable length if built as a simple pendulum TMD (like Taipei 101): L = g / w^2 [m]."""
        return G / self.omega ** 2

    def as_dict(self) -> dict:
        d = asdict(self)
        d.update(period_s=self.period, freq_hz=self.omega / (2 * np.pi), zeta=self.zeta,
                 pendulum_length_m=self.pendulum_length,
                 steel_volume_m3=self.mass / STEEL_DENSITY, concrete_volume_m3=self.mass / CONCRETE_DENSITY)
        return d


# --------------------------------------------------------------------------------------- closed-form rules

def den_hartog(mu: float) -> tuple[float, float]:
    """Optimal (frequency ratio, damping ratio) for harmonic FORCE on an undamped primary (Den Hartog 1956)."""
    return 1 / (1 + mu), float(np.sqrt(3 * mu / (8 * (1 + mu) ** 3)))


def warburton(mu: float) -> tuple[float, float]:
    """Optimal (frequency ratio, damping ratio) for BASE ACCELERATION minimising primary displacement
    (Warburton 1982) - the relevant case for earthquakes."""
    f = np.sqrt(1 - mu / 2) / (1 + mu)
    z = np.sqrt(mu * (1 - mu / 4) / (4 * (1 + mu) * (1 - mu / 2)))
    return float(f), float(z)


# --------------------------------------------------------------------------------------- system assembly

def attach(system_or_building, tmd: TMD) -> LinearSystem:
    """Return a new LinearSystem with the TMD as an extra DOF."""
    s = system_or_building if isinstance(system_or_building, LinearSystem) else LinearSystem.from_building(system_or_building)
    n = s.n
    f = tmd.floor % s.n_struct
    M = np.zeros((n + 1, n + 1)); C = np.zeros_like(M); K = np.zeros_like(M)
    M[:n, :n], C[:n, :n], K[:n, :n] = s.M, s.C, s.K
    M[n, n] = tmd.mass
    for Mat, val in ((K, tmd.stiffness), (C, tmd.damping)):
        Mat[f, f] += val
        Mat[n, n] += val
        Mat[f, n] -= val
        Mat[n, f] -= val
    return LinearSystem(M, C, K, np.append(s.r, 1.0), s.n_struct, s.labels + [f"TMD@{f}"])


# --------------------------------------------------------------------------------------- design

def design(building: ShearBuilding, mass_ratio: float = 0.02, mode: int = 0, floor: int = -1,
           method: str = "optimize") -> tuple[TMD, dict]:
    """Size a TMD for `mode` of `building`.

    mass_ratio : TMD mass / generalised modal mass (typical 0.01-0.05)
    method     : 'den_hartog', 'warburton' (closed form) or 'optimize' (numerical H-infinity
                 optimisation of the roof displacement transfer function, starting from Warburton;
                 accounts for structural damping and higher modes)
    """
    if not 0 < mass_ratio < 0.5:
        raise ValueError("mass_ratio should be between 0 and 0.5 (typically 0.01-0.05)")
    mr = building.modal()
    ws = float(mr.omega[mode])
    Mstar = building.generalized_mass_at(mode, floor)
    md = mass_ratio * Mstar
    f0, z0 = warburton(mass_ratio) if method != "den_hartog" else den_hartog(mass_ratio)

    def make(f, z):
        wd = f * ws
        return TMD(md, md * wd ** 2, 2 * z * md * wd, floor)

    tmd = make(f0, z0)
    info = {"method": method, "mass_ratio": mass_ratio, "target_mode": mode + 1, "target_period_s": 2 * np.pi / ws,
            "generalized_mass_kg": Mstar, "mass_fraction_of_building": md / building.total_mass}
    if method == "optimize":
        base = LinearSystem.from_building(building)
        w = np.linspace(0.5 * ws, 1.6 * ws, 500)

        def peak(x):
            f, z = x
            if f <= 0.3 or z <= 0.001 or z > 0.6:
                return 1e9
            return float(np.max(np.abs(frf(attach(base, make(f, z)), w))))

        res = minimize(peak, [f0, z0], method="Nelder-Mead", options={"xatol": 1e-4, "fatol": 1e-9, "maxiter": 400})
        tmd = make(*res.x)
        info["closed_form_start"] = {"freq_ratio": f0, "zeta": z0}
    info["freq_ratio"] = tmd.omega / ws
    info["tmd"] = tmd.as_dict()
    return tmd, info


def detuning_study(building: ShearBuilding, tmd: TMD, variations=np.linspace(-0.2, 0.2, 21)) -> dict:
    """How well does the TMD work if the real building stiffness differs from the model?
    Returns peak roof FRF with/without TMD for each stiffness variation."""
    ws = building.modal().omega[0]
    w = np.linspace(0.3 * ws, 2.0 * ws, 600)
    with_t, without = [], []
    for dv in variations:
        b = ShearBuilding(building.masses, building.stiffnesses * (1 + dv), building.damping_ratio, building.heights)
        s = LinearSystem.from_building(b)
        without.append(float(np.max(np.abs(frf(s, w)))))
        with_t.append(float(np.max(np.abs(frf(attach(s, tmd), w)))))
    with_t, without = np.array(with_t), np.array(without)
    return {"stiffness_change": np.asarray(variations), "peak_without": without, "peak_with": with_t,
            "reduction": 1 - with_t / without}
