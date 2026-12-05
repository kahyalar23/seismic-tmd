"""ESM downloader tests with an offline fake server that returns ESM's real response formats."""
import io
import zipfile

import numpy as np
import pytest
import yaml

from seismictmd import esm
from seismictmd.ground_motion import load
from seismictmd.report import run_study

EVENTS_TXT = (
    "ev_id|origin_time|latitude|longitude|depth_km|origin_ref_abbr|mag_value|mag_type_code|mag_ref_abbr|event_name\n"
    "INT-20230206_0000222|2023-02-06T10:24:48|38.0134|37.1833|8.3439|ISC-webservice|7.5|mw|EMSC-CSEM|CENTRAL_TURKEY\n"
    "INT-20230206_0000008|2023-02-06T01:17:35|37.2186|37.0726|9.0088|ISC-webservice|7.7|mw|Pondrelli|CENTRAL_TURKEY\n")

FLATFILE = (
    "esm_event_id;network_code;station_code;location_code;channel_code;st_latitude;st_longitude;epi_dist;jb_dist;"
    "preferred_vs30_m_s;preferred_ec8_code;u_pga;v_pga;rotd50_pga;processing_type;quality_class\n"
    "INT-20230206_0000008;TK;2708;;HN;37.4;37.0;45.1;0.97;210;C;900.0;950.0;932.2;MP;BEST\n"
    "INT-20230206_0000008;TK;2715;;HN;37.5;37.2;60.2;4.52;794;A;300.0;420.0;364.2;MP;BEST\n"
    "INT-20230206_0000008;KO;KHMN;;HN;37.6;36.9;70.3;0;587;B;600.0;500.0;537.2;MP;GOOD\n"
    "INT-20230206_0000008;TK;3116;;HN;37.9;37.5;90.0;13.7;513;B;150.0;170.0;169.7;MP;BEST\n")


def dyna_file(station, cha, values, per_line=1):
    header = [f"EVENT_NAME: CENTRAL_TURKEY", "EVENT_ID: INT-20230206_0000008", "EVENT_DATE_YYYYMMDD: 20230206",
              "MAGNITUDE_W: 7.7", f"NETWORK: TK", f"STATION_CODE: {station}", f"STREAM: {cha}",
              "UNITS: cm/s^2", f"NDATA: {len(values)}", "SAMPLING_INTERVAL_S: 0.010000",
              f"PGA_CM/S^2: {max(values, key=abs):.6f}", "LOW_CUT_FREQUENCY_HZ: 0.05", "USER1: MP"]
    header += [f"USER{k}:" for k in range(2, 52)]  # DYNA 1.2 has a 64-line header
    rows = [" ".join(f"{v:.6E}" for v in values[i:i + per_line]) for i in range(0, len(values), per_line)]
    return "\n".join(header + rows) + "\n"


def fake_zip(station):
    t = np.arange(0, 20, 0.01)
    rng = np.random.default_rng(int(station) if station.isdigit() else 7)
    buf = io.BytesIO()
    with zipfile.ZipFile(buf, "w") as z:
        for cha, amp in (("HNE", 300.0), ("HNN", 200.0), ("HNZ", 100.0)):
            v = list(amp * np.sin(2 * np.pi * 1.2 * t) * np.exp(-0.15 * t) + rng.normal(0, 5, len(t)))
            name = f"TK.{station}..{cha}.D.INT-20230206_0000008.ACC.MP.ASC"
            z.writestr(name, dyna_file(station, cha, v, per_line=5 if cha == "HNN" else 1))
    return buf.getvalue()


@pytest.fixture
def fake_esm(monkeypatch):
    calls = []

    def _get(url, timeout=120.0, retries=2):
        calls.append(url)
        if "/fdsnws/event/" in url:
            return EVENTS_TXT.encode()
        if "/flatfile/" in url:
            return FLATFILE.encode()
        if "/eventdata/" in url:
            assert "location=" not in url  # ESM rejects location=-- for blank location codes
            station = url.split("station=")[1].split("&")[0]
            if station == "3116":
                raise esm.ESMError("No data (204)")
            return fake_zip(station)
        raise AssertionError(url)

    monkeypatch.setattr(esm, "_get", _get)
    return calls


def test_find_events_parses_fdsn_text(fake_esm):
    ev = esm.find_events("2023-02-06", "2023-02-06", 6.5)
    assert [e.id for e in ev] == ["INT-20230206_0000008", "INT-20230206_0000222"]  # sorted by magnitude
    assert ev[0].magnitude == 7.7
    assert "starttime=2023-02-06T00%3A00%3A00" in fake_esm[0] and "endtime=2023-02-06T23%3A59%3A59" in fake_esm[0]


def test_list_and_select_records(fake_esm):
    recs = esm.list_records("INT-20230206_0000008", max_jb_km=20, min_vs30=360)
    assert len(recs) == 4 and "max-joynerboore-distance=20" in fake_esm[0] and "min-vs30=360" in fake_esm[0]
    by_dist = esm.select_records(recs, 2)
    assert [r.station for r in by_dist] == ["KHMN", "2708"]
    assert esm.select_records(recs, 1, "pga")[0].station == "2708"
    assert recs[1].stronger_horizontal == "V" and recs[2].stronger_horizontal == "U"


def test_dyna_file_with_several_values_per_line(tmp_path):
    vals = [1.0, -2.0, 3.0, -4.0, 5.0, 6.0, -7.0]
    p = tmp_path / "TK.X..HNN.ACC.ASC"
    p.write_text(dyna_file("X", "HNN", vals, per_line=5))
    gm = load(p)
    assert gm.dt == pytest.approx(0.01) and np.allclose(gm.acc, np.array(vals) / 100)


def test_download_pipeline_and_study(fake_esm, tmp_path):
    res = esm.fetch_event_records("INT-20230206_0000008", tmp_path / "records", count=3, log=lambda *_: None)
    assert [r["station"].split(".")[1] for r in res] == ["KHMN", "2708", "2715"]  # 3116 failed -> skipped
    assert res[1]["component"] == "V" and res[1]["file"].endswith("HNN.D.INT-20230206_0000008.ACC.MP.ASC")
    folder = tmp_path / "records" / "INT-20230206_0000008"
    assert (folder / "selection.csv").exists() and "Luzi" in (folder / "CITATION.txt").read_text()
    assert "records:" in (folder / "records.yaml").read_text()

    # cached: a second call downloads nothing new
    n = len(fake_esm)
    esm.fetch_event_records("INT-20230206_0000008", tmp_path / "records", count=3, log=lambda *_: None)
    assert sum("/eventdata/" in u for u in fake_esm[n:]) == 1  # only the failing station is retried

    tpl = tmp_path / "tpl.yaml"
    tpl.write_text(yaml.safe_dump({
        "building": {"type": "uniform", "n_stories": 4, "mass_t": 300, "stiffness_kN_m": 400000, "name": "T"},
        "site": {"SS": 1.0, "S1": 0.3, "site_class": "ZC"}, "tmd": {"mass_ratio": 0.03, "method": "warburton"}}))
    cfg_path = esm.write_study_config(tpl, res, tmp_path / "study.yaml")
    cfg = yaml.safe_load(cfg_path.read_text())
    assert len(cfg["records"]) == 3 and cfg["records"][0]["file"].startswith("records/")
    R = run_study(cfg, tmp_path / "out", base_dir=tmp_path)
    assert len(R["records"]) == 3 and (tmp_path / "out" / "report.html").exists()


def test_cli_esm_commands(fake_esm, tmp_path, capsys):
    from seismictmd.cli import main
    assert main(["esm", "events", "--start", "2023-02-06", "--end", "2023-02-06", "--min-mag", "6.5"]) == 0
    assert "INT-20230206_0000008" in capsys.readouterr().out
    assert main(["esm", "records", "INT-20230206_0000008", "--max-jb", "20"]) == 0
    assert "TK.2708" in capsys.readouterr().out
    assert main(["esm", "download", "INT-20230206_0000008", "--count", "2", "--out", str(tmp_path)]) == 0
    assert "2 records saved" in capsys.readouterr().out


def test_network_errors_are_reported(monkeypatch):
    def boom(url, timeout=120.0, retries=2):
        raise esm.ESMError("ESM request failed")
    monkeypatch.setattr(esm, "_get", boom)
    from seismictmd.cli import main
    assert main(["esm", "events", "--start", "2023-02-06", "--end", "2023-02-07"]) == 1
