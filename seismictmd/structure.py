"""Shear-building model of a multi-storey structure.

Each floor is a lumped mass connected to the floor below by a lateral spring
(the storey stiffness).  This is the standard model used for preliminary
seismic design of regular buildings and for sizing tuned mass dampers.

Units (SI throughout): mass [kg], stiffness [N/m], length [m], time [s].
"""
from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
from scipy import linalg


@dataclass
class ModalResult:
    omega: np.ndarray          # natural circular frequencies [rad/s]
    shapes: np.ndarray         # mode shapes, columns, mass-normalised (phi^T M phi = 1)
    participation: np.ndarray  # modal participation factors Gamma_n
    effective_mass: np.ndarray  # effective modal masses [kg]

    @property
    def periods(self) -> np.ndarray:
        return 2 * np.pi / self.omega

    @property
    def frequencies_hz(self) -> np.ndarray:
        return self.omega / (2 * np.pi)

    @property
    def mass_ratio(self) -> np.ndarray:
        return self.effective_mass / self.effective_mass.sum()


@dataclass
class ShearBuilding:
    """Lumped-mass shear building.

    Parameters
    ----------
    masses : floor masses from first floor to roof [kg]
    stiffnesses : storey lateral stiffnesses from first storey to top [N/m]
    damping_ratio : modal damping ratio applied with Rayleigh damping (modes 1 and n)
    heights : storey heights [m] (used for drift ratios and plots)
    """

    masses: np.ndarray
    stiffnesses: np.ndarray
    damping_ratio: float = 0.05
    heights: np.ndarray | None = None
    name: str = "Building"
    _modal: ModalResult | None = field(default=None, init=False, repr=False)

    def __post_init__(self):
        self.masses = np.asarray(self.masses, dtype=float)
        self.stiffnesses = np.asarray(self.stiffnesses, dtype=float)
        if self.masses.shape != self.stiffnesses.shape or self.masses.ndim != 1:
            raise ValueError("masses and stiffnesses must be 1-D arrays of equal length")
        if np.any(self.masses <= 0) or np.any(self.stiffnesses <= 0):
            raise ValueError("masses and stiffnesses must be positive")
        if not 0 <= self.damping_ratio < 1:
            raise ValueError("damping_ratio must be in [0, 1)")
        if self.heights is None:
            self.heights = np.full(self.n, 3.0)
        self.heights = np.asarray(self.heights, dtype=float)
        if self.heights.shape != self.masses.shape:
            raise ValueError("heights must have one value per storey")

    # ------------------------------------------------------------------ builders
    @classmethod
    def uniform(cls, n: int, mass: float, stiffness: float, damping_ratio: float = 0.05,
                height: float = 3.0, name: str = "Uniform building") -> "ShearBuilding":
        return cls(np.full(n, mass), np.full(n, stiffness), damping_ratio, np.full(n, height), name)

    @classmethod
    def from_frame(cls, n_stories: int, story_height: float, floor_area: float,
                   columns: list[dict], E: float = 30e9, unit_weight: float = 12.0,
                   cracked_factor: float = 0.7, damping_ratio: float = 0.05,
                   first_story_height: float | None = None, name: str = "RC frame") -> "ShearBuilding":
        """Estimate a shear building from basic RC frame data.

        columns : list of {"b": width [m], "h": depth in loading direction [m], "count": n}
        unit_weight : equivalent seismic weight per floor area [kN/m2] (dead + participating live load;
                      typical RC residential 10-14 kN/m2)
        cracked_factor : effective-stiffness factor for cracked concrete (TBDY 2018 uses 0.7 for columns)
        Storey stiffness assumes columns fixed at both ends (rigid beams): k = sum 12 E I / h^3.
        This is an upper-bound estimate; for flexible beams multiply by ~0.5-0.8 or supply measured values.
        """
        heights = np.full(n_stories, float(story_height))
        if first_story_height:
            heights[0] = first_story_height
        EI = sum(cracked_factor * E * c["b"] * c["h"] ** 3 / 12 * c.get("count", 1) for c in columns)
        k = 12 * EI / heights ** 3
        m = np.full(n_stories, unit_weight * 1e3 * floor_area / 9.81)
        return cls(m, k, damping_ratio, heights, name)

    # ------------------------------------------------------------------ matrices
    @property
    def n(self) -> int:
        return len(self.masses)

    @property
    def M(self) -> np.ndarray:
        return np.diag(self.masses)

    @property
    def K(self) -> np.ndarray:
        k = self.stiffnesses
        n = self.n
        K = np.zeros((n, n))
        for i in range(n):
            K[i, i] += k[i]
            if i + 1 < n:
                K[i, i] += k[i + 1]
                K[i, i + 1] = K[i + 1, i] = -k[i + 1]
        return K

    @property
    def C(self) -> np.ndarray:
        """Rayleigh damping giving `damping_ratio` in the first and last modes."""
        om = self.modal().omega
        z = self.damping_ratio
        if self.n == 1:
            return 2 * z * om[0] * self.M
        wi, wj = om[0], om[-1]
        a0 = 2 * z * wi * wj / (wi + wj)
        a1 = 2 * z / (wi + wj)
        return a0 * self.M + a1 * self.K

    @property
    def elevations(self) -> np.ndarray:
        return np.cumsum(self.heights)

    @property
    def total_mass(self) -> float:
        return float(self.masses.sum())

    # ------------------------------------------------------------------ modal analysis
    def modal(self) -> ModalResult:
        if self._modal is None:
            w2, phi = linalg.eigh(self.K, self.M)
            w2 = np.clip(w2, 0, None)
            # mass-normalise and make roof component positive
            for j in range(phi.shape[1]):
                phi[:, j] /= np.sqrt(phi[:, j] @ self.M @ phi[:, j])
                if phi[-1, j] < 0:
                    phi[:, j] *= -1
            r = np.ones(self.n)
            gamma = phi.T @ self.M @ r
            self._modal = ModalResult(np.sqrt(w2), phi, gamma, gamma ** 2)
        return self._modal

    def generalized_mass_at(self, mode: int = 0, floor: int = -1) -> float:
        """Modal mass of `mode` normalised to unit displacement at `floor` (used for TMD sizing)."""
        phi = self.modal().shapes[:, mode]
        return float(1.0 / phi[floor] ** 2)  # phi^T M phi = 1

    def summary(self) -> str:
        mr = self.modal()
        lines = [f"{self.name}: {self.n} storeys, total mass {self.total_mass / 1e3:,.0f} t, "
                 f"height {self.elevations[-1]:.1f} m, damping {self.damping_ratio:.1%}"]
        for j in range(min(self.n, 5)):
            lines.append(f"  Mode {j + 1}: T = {mr.periods[j]:.3f} s, f = {mr.frequencies_hz[j]:.3f} Hz, "
                         f"effective mass {mr.mass_ratio[j]:.1%}")
        return "\n".join(lines)
