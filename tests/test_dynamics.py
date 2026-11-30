"""Integrator verification against closed-form solutions."""
import numpy as np
import pytest

from seismictmd import GroundMotion, LinearSystem, ShearBuilding, response_spectrum, time_history
from seismictmd.dynamics import cqc_rho, response_spectrum_analysis
from seismictmd.ground_motion import G


def sdof(T=0.8, zeta=0.05, m=1e4):
    w = 2 * np.pi / T
    return ShearBuilding([m], [m * w ** 2], damping_ratio=zeta), w


def test_step_acceleration_matches_closed_form():
    b, w = sdof(zeta=0.05)
    z = 0.05
    a0, dt = 2.0, 0.01
    gm = GroundMotion(dt, np.full(1001, a0))
    res = time_history(LinearSystem.from_building(b), gm)
    t = gm.time
    wd = w * np.sqrt(1 - z ** 2)
    exact = -(a0 / w ** 2) * (1 - np.exp(-z * w * t) * (np.cos(wd * t) + z / np.sqrt(1 - z ** 2) * np.sin(wd * t)))
    assert np.max(np.abs(res["u"][0] - exact)) < 1e-9 * a0


def test_harmonic_steady_state_amplitude():
    b, w = sdof(T=0.5, zeta=0.1)
    f, a = 1.5, 1.0  # Hz, m/s2
    dt = 0.002
    t = np.arange(0, 40, dt)
    res = time_history(LinearSystem.from_building(b), GroundMotion(dt, a * np.sin(2 * np.pi * f * t)))
    r = 2 * np.pi * f / w
    exact = a / w ** 2 / np.sqrt((1 - r ** 2) ** 2 + (2 * 0.1 * r) ** 2)
    late = res["u"][0][t > 30]
    assert np.max(np.abs(late)) == pytest.approx(exact, rel=1e-3)


def test_base_shear_equals_spring_force_for_sdof():
    b, w = sdof()
    rng = np.random.default_rng(0)
    gm = GroundMotion(0.01, rng.standard_normal(500))
    s = LinearSystem.from_building(b)
    res = time_history(s, gm)
    expected = b.stiffnesses[0] * res["u"][0] + b.C[0, 0] * res["v"][0]
    assert np.allclose(res["base_shear"], expected)


def test_response_spectrum_consistent_with_time_history():
    rng = np.random.default_rng(1)
    gm = GroundMotion(0.01, rng.standard_normal(1500))
    for T in (0.2, 1.0, 2.5):
        b, _ = sdof(T=T)
        peak = np.max(np.abs(time_history(LinearSystem.from_building(b), gm)["u"][0]))
        assert response_spectrum(gm, [T])["Sd"][0] == pytest.approx(peak, rel=1e-9)


def test_rigid_structure_psa_equals_pga():
    rng = np.random.default_rng(2)
    gm = GroundMotion(0.005, np.convolve(rng.standard_normal(4000), np.ones(20) / 20, "same"))
    assert response_spectrum(gm, [0.01])["PSA"][0] == pytest.approx(gm.pga, rel=0.02)


def test_cqc_rho_properties():
    assert cqc_rho(5.0, 5.0, 0.05, 0.05) == pytest.approx(1.0)
    assert cqc_rho(5.0, 20.0, 0.05, 0.05) < 0.01  # well separated modes are uncorrelated


def test_rsa_sdof_base_shear_is_m_times_sa():
    b, w = sdof(T=1.0, m=2e5)
    r = response_spectrum_analysis(b, lambda T: 0.5)
    assert r["base_shear_kN"] * 1e3 == pytest.approx(2e5 * 0.5 * G)
    assert r["floor_disp_m"][0] == pytest.approx(0.5 * G / w ** 2)
