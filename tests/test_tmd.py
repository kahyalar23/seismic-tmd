import numpy as np
import pytest

from seismictmd import LinearSystem, ShearBuilding, attach, design, frf, time_history, warburton, synthetic
from seismictmd.tmd import den_hartog, detuning_study


def test_closed_form_rules():
    f, z = den_hartog(0.05)
    assert f == pytest.approx(1 / 1.05) and z == pytest.approx(np.sqrt(0.15 / (8 * 1.05 ** 3)))
    f, z = warburton(0.02)
    assert 0.97 < f < 0.99 and 0.06 < z < 0.08


def test_numerical_optimum_matches_warburton_for_undamped_sdof():
    """Validates the optimiser against the published closed-form optimum (Warburton 1982)."""
    mu = 0.02
    b = ShearBuilding([1e6], [4e7], damping_ratio=0.0)
    tmd, info = design(b, mu, method="optimize")
    f_w, z_w = warburton(mu)
    assert info["freq_ratio"] == pytest.approx(f_w, rel=0.01)
    assert tmd.zeta == pytest.approx(z_w, rel=0.25)  # the H-infinity optimum is flat in damping


def test_equal_peak_property():
    b = ShearBuilding.uniform(8, 5e5, 8e8, damping_ratio=0.02)
    tmd, _ = design(b, 0.03, method="optimize")
    ws = b.modal().omega[0]
    w = np.linspace(0.6 * ws, 1.4 * ws, 3000)
    h = np.abs(frf(attach(b, tmd), w))
    from scipy.signal import find_peaks
    pk, _ = find_peaks(h)
    top2 = np.sort(h[pk])[-2:]
    assert top2[0] / top2[1] > 0.95  # two nearly equal peaks


def test_tmd_reduces_peak_frf_substantially():
    b = ShearBuilding.uniform(10, 5e5, 8e8, damping_ratio=0.05)
    tmd, _ = design(b, 0.03)
    ws = b.modal().omega[0]
    w = np.linspace(0.3 * ws, 2 * ws, 800)
    s0 = LinearSystem.from_building(b)
    red = 1 - np.max(np.abs(frf(attach(s0, tmd), w))) / np.max(np.abs(frf(s0, w)))
    assert red > 0.3


def test_attach_adds_one_dof_and_preserves_mass():
    b = ShearBuilding.uniform(5, 1e5, 2e8)
    tmd, _ = design(b, 0.02, method="warburton")
    s = attach(b, tmd)
    assert s.n == 6 and s.M.trace() == pytest.approx(b.total_mass + tmd.mass)
    assert np.allclose(s.K, s.K.T) and np.allclose(s.C, s.C.T)


def test_low_frequency_response_unchanged_by_tmd():
    b = ShearBuilding.uniform(5, 1e5, 2e8)
    tmd, _ = design(b, 0.05)
    w = np.array([1e-3])
    s0 = LinearSystem.from_building(b)
    # quasi-static: roof displacement = K^-1 (M + m_tmd at roof) r ... extra TMD mass adds load only
    assert abs(frf(attach(s0, tmd), w)[0]) == pytest.approx(abs(frf(s0, w)[0]), rel=0.1)


def test_time_history_reduction_and_stroke():
    b = ShearBuilding.uniform(10, 5e5, 8e8, damping_ratio=0.03)
    tmd, _ = design(b, 0.03)
    gm = synthetic(0.2, 40, seed=5, site_freq=b.modal().frequencies_hz[0])
    s0 = LinearSystem.from_building(b)
    s1 = attach(s0, tmd)
    rms0 = np.sqrt(np.mean(time_history(s0, gm)["u"][9] ** 2))
    r1 = time_history(s1, gm)
    assert np.sqrt(np.mean(r1["u"][9] ** 2)) < 0.85 * rms0
    assert np.max(np.abs(r1["u"][10] - r1["u"][9])) > 0  # TMD moves relative to roof


def test_detuning_study_peaks_near_zero_error():
    b = ShearBuilding.uniform(6, 3e5, 5e8, damping_ratio=0.02)
    tmd, _ = design(b, 0.02)
    d = detuning_study(b, tmd, np.linspace(-0.2, 0.2, 9))
    assert np.argmax(d["reduction"]) in (3, 4, 5)
    assert np.all(d["reduction"] > 0)


def test_tmd_physical_quantities():
    b = ShearBuilding.uniform(10, 5e5, 8e8)
    tmd, info = design(b, 0.02)
    assert tmd.pendulum_length == pytest.approx(9.80665 * (tmd.period / (2 * np.pi)) ** 2)
    assert info["tmd"]["steel_volume_m3"] == pytest.approx(tmd.mass / 7850)
