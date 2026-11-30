import numpy as np
import pytest

from seismictmd import ShearBuilding


def test_two_story_hand_calculation():
    # m = k = 1: det(K - w2 M) = 0 -> w2 = (3 -+ sqrt5)/2
    b = ShearBuilding.uniform(2, 1.0, 1.0, damping_ratio=0.0)
    w2 = b.modal().omega ** 2
    assert np.allclose(w2, [(3 - 5 ** 0.5) / 2, (3 + 5 ** 0.5) / 2])


@pytest.mark.parametrize("n", [1, 3, 10, 25])
def test_uniform_building_closed_form(n):
    # Uniform shear building: w_j = 2 sqrt(k/m) sin((2j-1) pi / (2(2n+1)))
    m, k = 2.0e5, 3.0e8
    b = ShearBuilding.uniform(n, m, k)
    j = np.arange(1, n + 1)
    exact = 2 * np.sqrt(k / m) * np.sin((2 * j - 1) * np.pi / (2 * (2 * n + 1)))
    assert np.allclose(b.modal().omega, exact, rtol=1e-10)


def test_effective_masses_sum_to_total_mass():
    b = ShearBuilding([3e5, 2.8e5, 2.5e5, 2e5], [4e8, 3.5e8, 3e8, 2e8])
    assert b.modal().effective_mass.sum() == pytest.approx(b.total_mass, rel=1e-10)


def test_mass_normalised_modes():
    b = ShearBuilding.uniform(6, 1e5, 2e8)
    phi = b.modal().shapes
    assert np.allclose(phi.T @ b.M @ phi, np.eye(6), atol=1e-10)


def test_rayleigh_damping_hits_target_in_first_and_last_mode():
    b = ShearBuilding.uniform(8, 1e5, 2e8, damping_ratio=0.05)
    phi, w = b.modal().shapes, b.modal().omega
    zeta = np.diag(phi.T @ b.C @ phi) / (2 * w)
    assert zeta[0] == pytest.approx(0.05) and zeta[-1] == pytest.approx(0.05)
    assert np.all(zeta[1:-1] < 0.05)  # Rayleigh damping dips between the anchor modes


def test_from_frame_stiffness():
    b = ShearBuilding.from_frame(3, 3.0, 100, [{"b": 0.4, "h": 0.6, "count": 10}], E=30e9, cracked_factor=1.0)
    I = 0.4 * 0.6 ** 3 / 12
    assert b.stiffnesses[0] == pytest.approx(10 * 12 * 30e9 * I / 27)
    assert b.masses[0] == pytest.approx(12e3 * 100 / 9.81)


def test_invalid_input():
    with pytest.raises(ValueError):
        ShearBuilding([1, 2], [1])
    with pytest.raises(ValueError):
        ShearBuilding([1, -2], [1, 1])
