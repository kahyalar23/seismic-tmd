import json

import yaml

from seismictmd.cli import main


def test_full_study_writes_report(tmp_path):
    cfg = {
        "building": {"type": "uniform", "n_stories": 4, "mass_t": 300, "stiffness_kN_m": 400000, "name": "Test"},
        "site": {"SS": 1.0, "S1": 0.3, "site_class": "ZC"},
        "records": [{"synthetic": {"pga_g": 0.2, "duration": 10, "seed": 1}}],
        "tmd": {"mass_ratio": 0.03, "method": "warburton"},
    }
    p = tmp_path / "c.yaml"
    p.write_text(yaml.safe_dump(cfg))
    out = tmp_path / "out"
    assert main(["run", str(p), "-o", str(out)]) == 0
    R = json.loads((out / "results.json").read_text())
    assert (out / "report.html").stat().st_size > 50_000
    assert R["metrics_mean_over_records"]["roof_disp_rms_m"]["reduction_pct"] > 0
    assert len(list((out / "figures").glob("*.png"))) == 6


def test_spectrum_command(capsys):
    assert main(["spectrum", "--SS", "1.0", "--S1", "0.3", "--tmax", "1"]) == 0
    assert "SDS=1.200" in capsys.readouterr().out


def test_bad_config_returns_error(tmp_path):
    p = tmp_path / "bad.yaml"
    p.write_text("building: {type: tower}\n")
    assert main(["modal", str(p)]) == 1


def test_inspect_command(tmp_path, capsys):
    p = tmp_path / "rec.asc"
    p.write_text("SAMPLING_INTERVAL_S: 0.01\nUNITS: cm/s^2\n" + "\n".join(str(v) for v in [0, 50, -100, 25, 0] * 40))
    assert main(["inspect", str(p)]) == 0
    out = capsys.readouterr().out
    assert "dt = 0.01 s" in out and "PGA = 0.102 g" in out
