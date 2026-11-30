"""Linear structural dynamics: time-history, frequency response and response-spectrum analysis."""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from scipy.linalg import expm, solve

from .ground_motion import G, GroundMotion
from .structure import ShearBuilding


@dataclass
class LinearSystem:
    """M u'' + C u' + K u = -M r a_g(t).  The first `n_struct` DOFs are building floors."""

    M: np.ndarray
    C: np.ndarray
    K: np.ndarray
    r: np.ndarray
    n_struct: int
    labels: list[str]

    @classmethod
    def from_building(cls, b: ShearBuilding) -> "LinearSystem":
        return cls(b.M, b.C, b.K, np.ones(b.n), b.n, [f"Floor {i + 1}" for i in range(b.n)])

    @property
    def n(self) -> int:
        return len(self.r)

    def eigen(self):
        """Complex eigenvalues -> natural frequencies [rad/s] and damping ratios (works for non-classical damping)."""
        n = self.n
        Minv = np.linalg.inv(self.M)
        A = np.block([[np.zeros((n, n)), np.eye(n)], [-Minv @ self.K, -Minv @ self.C]])
        lam = np.linalg.eigvals(A)
        lam = lam[np.imag(lam) > 1e-9]
        lam = lam[np.argsort(np.abs(lam))]
        wn = np.abs(lam)
        return wn, -np.real(lam) / wn


# ------------------------------------------------------------------------------------ time history

def time_history(system: LinearSystem, gm: GroundMotion, heights: np.ndarray | None = None) -> dict:
    """Exact state-space solution for piecewise-linear ground acceleration (no numerical damping,
    unconditionally stable, valid for any damping matrix).

    Returns relative displacements `u` [m] (n x N), velocities `v`, absolute accelerations `a_abs` [m/s^2],
    storey drifts (structure only), base shear [N] and time vector.
    """
    n, dt = system.n, gm.dt
    Minv = np.linalg.inv(system.M)
    A = np.block([[np.zeros((n, n)), np.eye(n)], [-Minv @ system.K, -Minv @ system.C]])
    B = np.concatenate([np.zeros(n), -system.r])
    aug = np.zeros((2 * n + 2, 2 * n + 2))
    aug[:2 * n, :2 * n] = A
    aug[:2 * n, 2 * n] = B
    aug[2 * n, 2 * n + 1] = 1.0
    E = expm(aug * dt)
    Ad, g0, g1 = E[:2 * n, :2 * n], E[:2 * n, 2 * n], E[:2 * n, 2 * n + 1]
    ag = gm.acc
    slope = np.diff(ag, append=ag[-1]) / dt
    N = len(ag)
    Z = np.zeros((2 * n, N))
    z = np.zeros(2 * n)
    for k in range(N - 1):
        z = Ad @ z + g0 * ag[k] + g1 * slope[k]
        Z[:, k + 1] = z
    u, v = Z[:n], Z[n:]
    a_abs = -Minv @ (system.K @ u + system.C @ v)
    ns = system.n_struct
    us = u[:ns]
    drift = np.diff(np.vstack([np.zeros(N), us]), axis=0)
    base_shear = -(system.M @ a_abs).sum(axis=0)
    out = {"t": gm.time, "u": u, "v": v, "a_abs": a_abs, "drift": drift, "base_shear": base_shear}
    if heights is not None:
        out["drift_ratio"] = drift / np.asarray(heights)[:, None]
    return out


def peak_summary(res: dict, system: LinearSystem, heights) -> dict:
    ns = system.n_struct
    drift_ratio = np.abs(res["drift"]) / np.asarray(heights)[:, None]
    s = {
        "roof_disp_peak_m": float(np.max(np.abs(res["u"][ns - 1]))),
        "roof_disp_rms_m": float(np.sqrt(np.mean(res["u"][ns - 1] ** 2))),
        "roof_acc_peak_g": float(np.max(np.abs(res["a_abs"][ns - 1])) / G),
        "max_drift_ratio": float(drift_ratio.max()),
        "base_shear_peak_kN": float(np.max(np.abs(res["base_shear"])) / 1e3),
        "floor_disp_peak_m": np.max(np.abs(res["u"][:ns]), axis=1).tolist(),
        "drift_ratio_peak": drift_ratio.max(axis=1).tolist(),
    }
    if system.n > ns:  # TMD stroke relative to its floor
        att = int(system.labels[-1].split("@")[-1]) if "@" in system.labels[-1] else ns - 1
        s["tmd_stroke_peak_m"] = float(np.max(np.abs(res["u"][-1] - res["u"][att])))
    return s


# ------------------------------------------------------------------------------------ frequency domain

def frf(system: LinearSystem, omega: np.ndarray, dof: int | None = None) -> np.ndarray:
    """Complex transfer function  u_dof(w) / a_g(w)  [m per m/s^2] (default dof: roof)."""
    dof = system.n_struct - 1 if dof is None else dof
    rhs = -system.M @ system.r
    out = np.empty(len(omega), dtype=complex)
    for i, w in enumerate(omega):
        D = system.K - w ** 2 * system.M + 1j * w * system.C
        out[i] = solve(D, rhs)[dof]
    return out


# ------------------------------------------------------------------------------------ response spectrum (modal)

def cqc_rho(wi, wj, zi, zj):
    """Der Kiureghian (1981) CQC correlation coefficient."""
    b = wj / wi
    num = 8 * np.sqrt(zi * zj) * (zi + b * zj) * b ** 1.5
    den = (1 - b ** 2) ** 2 + 4 * zi * zj * b * (1 + b ** 2) + 4 * (zi ** 2 + zj ** 2) * b ** 2
    return num / den


def response_spectrum_analysis(b: ShearBuilding, Sa_g, n_modes: int | None = None, R: float = 1.0) -> dict:
    """Modal response-spectrum analysis with CQC combination.

    Sa_g : callable T -> spectral acceleration [g] (e.g. a TBDYSpectrum)
    R    : response-modification (divides forces; displacements are reported elastic, i.e. not divided)
    """
    mr = b.modal()
    n_modes = n_modes or b.n
    z = b.damping_ratio
    disp, drift, shear, table = [], [], [], []
    for j in range(n_modes):
        w, phi, gam = mr.omega[j], mr.shapes[:, j], mr.participation[j]
        Sa = Sa_g(2 * np.pi / w) * G
        u = gam * phi * Sa / w ** 2
        f = b.M @ phi * gam * Sa  # equivalent lateral forces
        V = np.cumsum(f[::-1])[::-1]
        disp.append(u)
        drift.append(np.diff(np.concatenate([[0], u])))
        shear.append(V)
        table.append({"mode": j + 1, "T_s": 2 * np.pi / w, "Sa_g": Sa / G, "Gamma": float(gam),
                      "eff_mass_ratio": float(mr.mass_ratio[j]), "base_shear_kN": float(V[0] / 1e3)})
    disp, drift, shear = map(np.array, (disp, drift, shear))
    w = mr.omega[:n_modes]
    rho = np.array([[cqc_rho(w[i], w[j], z, z) for j in range(n_modes)] for i in range(n_modes)])

    def comb(X):
        return np.sqrt(np.maximum(np.einsum("in,ij,jn->n", X, rho, X), 0))

    D, Dr, V = comb(disp), comb(drift), comb(shear) / R
    return {"modes": table, "floor_disp_m": D, "drift_m": Dr, "drift_ratio": Dr / b.heights,
            "story_shear_kN": V / 1e3, "base_shear_kN": float(V[0] / 1e3),
            "base_shear_coeff": float(V[0] / (b.total_mass * G))}
