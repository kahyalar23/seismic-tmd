"""Live test against the real ESM server. Runs only with ESM_LIVE=1 (needs internet):

    ESM_LIVE=1 pytest -q tests/test_esm_live.py -s
"""
import os

import pytest

from seismictmd import esm

pytestmark = pytest.mark.skipif(os.environ.get("ESM_LIVE") != "1", reason="set ESM_LIVE=1 to query esm-db.eu")


def test_kahramanmaras_2023_end_to_end(tmp_path):
    events = esm.find_events("2023-02-06", "2023-02-06", 7.4)
    ids = [e.id for e in events]
    print("events:", [(e.id, e.magnitude) for e in events])
    assert "INT-20230206_0000008" in ids

    recs = esm.list_records("INT-20230206_0000008", max_jb_km=20)
    print(f"{len(recs)} records with Rjb <= 20 km")
    assert len(recs) >= 11

    res = esm.fetch_event_records("INT-20230206_0000008", tmp_path, count=2, max_jb_km=20)
    for r in res:
        print(r)
    assert len(res) == 2
    assert all(0.01 < r["pga_g"] < 3.0 and 0.001 <= r["dt"] <= 0.02 for r in res)
