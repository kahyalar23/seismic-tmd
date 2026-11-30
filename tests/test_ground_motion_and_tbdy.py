import numpy as np
import pytest

from seismictmd import TBDYSpectrum, load, scale_to_target, synthetic
from seismictmd.ground_motion import G, read_peer_at2
from seismictmd.tbdy import site_coefficients


def test_peer_at2_reader(tmp_path):
    vals = np.round(np.sin(np.arange(23) / 3) * 0.1, 6)
    body = "\n".join("  ".join(f"{v: .6E}" for v in vals[i:i + 5]) for i in range(0, 23, 5))
    p = tmp_path / "RSN1_TEST.AT2"
    p.write_text("PEER NGA STRONG MOTION DATABASE RECORD\nTest, 1/1/2000, Station, 0\n"
                 f"ACCELERATION TIME SERIES IN UNITS OF G\nNPTS=   23, DT=   .0100 SEC\n{body}\n")
    gm = read_peer_at2(p)
    assert gm.dt == 0.01 and len(gm.acc) == 23
    assert np.allclose(gm.acc, vals * G)


def test_afad_style_ascii_reader(tmp_path):
    p = tmp_path / "afad.asc"
    p.write_text("EVENT_NAME: test\nSAMPLING_INTERVAL_S: 0.005\nUNITS: cm/s^2\n" + "\n".join(["10.0", "-20.0", "5.0"]))
    gm = load(p)
    assert gm.dt == 0.005 and np.allclose(gm.acc, [0.1, -0.2, 0.05])


def test_two_column_csv(tmp_path):
    p = tmp_path / "rec.csv"
    p.write_text("time,acc\n0,0\n0.02,0.1\n0.04,-0.05\n")
    gm = load(p, unit="g")
    assert gm.dt == pytest.approx(0.02) and gm.pga_g == pytest.approx(0.1)


def test_synthetic_record_pga_and_reproducibility():
    a, b = synthetic(0.25, 20, seed=7), synthetic(0.25, 20, seed=7)
    assert a.pga_g == pytest.approx(0.25) and np.array_equal(a.acc, b.acc)


def test_tbdy_site_coefficients():
    assert site_coefficients(1.5, 0.6, "ZC") == (1.2, 1.4)
    Fs, F1 = site_coefficients(0.625, 0.15, "ZD")  # between grid points -> interpolated
    assert Fs == pytest.approx(1.3) and F1 == pytest.approx(2.3)
    with pytest.raises(ValueError):
        site_coefficients(1, 0.4, "ZF")


def test_tbdy_spectrum_shape():
    s = TBDYSpectrum(1.0, 0.3, "ZC")
    assert s.SDS == pytest.approx(1.2) and s.SD1 == pytest.approx(0.45)
    assert s.Sae(0.0) == pytest.approx(0.4 * s.SDS)
    assert s.Sae((s.TA + s.TB) / 2) == pytest.approx(s.SDS)
    assert s.Sae(2.0) == pytest.approx(s.SD1 / 2.0)
    assert s.Sae(8.0) == pytest.approx(s.SD1 * 6.0 / 64)


def test_scaling_reaches_target_in_band():
    from seismictmd.ground_motion import response_spectrum
    s = TBDYSpectrum(1.0, 0.3, "ZC")
    gm, f = scale_to_target(synthetic(0.1, 20, seed=3), s, T1=1.0)
    Ts = np.linspace(0.2, 1.5, 40)
    ratio = response_spectrum(gm, Ts)["PSA_g"] / s.Sae(Ts)
    assert ratio.min() == pytest.approx(1.0, rel=1e-6) and f > 0
