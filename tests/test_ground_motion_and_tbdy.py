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


def test_afad_style_ascii_reader(tmp_path):  # minimal header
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


def test_esm_style_afad_file_with_full_header(tmp_path):
    p = tmp_path / "TK.4614.HNE.ACC.ASC"
    header = ["EVENT_NAME: Kahramanmaras", "EVENT_DATE_YYYYMMDD: 20230206", "MAGNITUDE_W: 7.7",
              "NETWORK: TK", "STATION_CODE: 4614", "STREAM: HNE", "UNITS: cm/s^2",
              "SAMPLING_INTERVAL_S: 0.010000", "NDATA: 4", "PGA_CM/S^2: -300.0"]
    p.write_text("\n".join(header + ["100.0", "-300.0", "50.0", "0.0"]) + "\n")
    gm = load(p)
    assert gm.dt == pytest.approx(0.01)
    assert np.allclose(gm.acc, [1.0, -3.0, 0.5, 0.0])


def test_old_afad_three_component_file(tmp_path):
    p = tmp_path / "20030501002704_1201.txt"
    rows = ["  1.5  -2.0   0.3", " -4.0   6.0  -0.1", "  2.0  -1.0   0.2"]
    p.write_text("STATION: 1201 BINGOL\nSAMPLE INTERVAL : 0.005\nUNIT: gal\n  N-S    E-W    U-D\n" + "\n".join(rows) + "\n")
    ns, ew, ud = (load(p, component=c) for c in ("NS", "EW", "UD"))
    assert ns.dt == pytest.approx(0.005)
    assert np.allclose(ns.acc, [0.015, -0.04, 0.02])
    assert np.allclose(ew.acc, [-0.02, 0.06, -0.01])
    assert np.allclose(ud.acc, [0.003, -0.001, 0.002])
    assert np.allclose(load(p, component=1).acc, ew.acc)


def test_time_column_is_detected_and_sampling_rate_header(tmp_path):
    p = tmp_path / "rec.csv"
    p.write_text("time,ax,ay\n0,0.01,0.02\n0.02,0.03,-0.01\n0.04,-0.02,0.00\n")
    gm = load(p, unit="g", component=1)
    assert gm.dt == pytest.approx(0.02) and np.allclose(gm.acc / 9.80665, [0.02, -0.01, 0.0])
    q = tmp_path / "rate.txt"
    q.write_text("SAMPLING RATE (Hz): 200\nUNITS: cm/s2\n1\n2\n3\n")
    assert load(q).dt == pytest.approx(0.005)


def test_missing_sampling_interval_is_reported(tmp_path):
    p = tmp_path / "nodt.txt"
    p.write_text("1\n2\n3\n")
    with pytest.raises(ValueError, match="sampling interval"):
        load(p)
    assert load(p, dt=0.01, unit="g").duration == pytest.approx(0.02)
