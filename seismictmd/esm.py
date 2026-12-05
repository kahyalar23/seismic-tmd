"""Download real earthquake records from the Engineering Strong-Motion database (ESM, https://esm-db.eu).

Uses ESM's public web services (HTTP GET, no account needed for public data):

* ``/fdsnws/event/1/query``      find earthquakes (time, magnitude, location)
* ``/esmws/flatfile/1/query``    list the records of an event with distance, Vs30, PGA ...
* ``/esmws/eventdata/1/query``   download processed acceleration time series (``format=ascii`` -> zip)

Only the Python standard library is used. Downloads are cached: a record that is already on disk
is not downloaded again.

Please cite ESM and the network operator when you use the data (see ``CITATION`` below).
"""
from __future__ import annotations

import csv
import io
import time
import urllib.parse
import urllib.request
import zipfile
from dataclasses import dataclass
from pathlib import Path

BASE_URL = "https://esm-db.eu"
USER_AGENT = "seismic-tmd (https://github.com/kahyalar23/seismic-tmd)"
CITATION = ("Luzi L., Lanzano G., Felicetta C., D'Amico M.C., Russo E., Sgobba S., Pacor F. & ORFEUS Working "
            "Group 5 (2020). Engineering Strong Motion Database (ESM), version 2.0. INGV. "
            "https://doi.org/10.13127/ESM.2  —  Turkish records: AFAD, Turkish National Strong-Motion "
            "Network (TK), https://doi.org/10.7914/SN/TK")


class ESMError(RuntimeError):
    pass


# ----------------------------------------------------------------------------------------------- HTTP

def _get(url: str, timeout: float = 120.0, retries: int = 2) -> bytes:
    """HTTP GET with a couple of retries (ESM can be slow for large requests)."""
    last = None
    for attempt in range(retries + 1):
        try:
            req = urllib.request.Request(url, headers={"User-Agent": USER_AGENT})
            with urllib.request.urlopen(req, timeout=timeout) as r:
                return r.read()
        except urllib.error.HTTPError as e:
            if e.code in (204, 404):
                raise ESMError(f"No data for this request ({e.code}): {url}") from e
            if 400 <= e.code < 500:  # our request is wrong: retrying will not help
                try:
                    detail = e.read()[:300].decode("utf-8", "replace")
                except Exception:  # noqa: BLE001
                    detail = ""
                raise ESMError(f"ESM rejected the request (HTTP {e.code}) {detail}\n{url}") from e
            last = e
        except (urllib.error.URLError, TimeoutError, ConnectionError) as e:
            last = e
        time.sleep(2 * (attempt + 1))
    raise ESMError(f"ESM request failed after {retries + 1} attempts: {last}\n{url}")


def _url(path: str, **params) -> str:
    q = {k.replace("_", "-"): v for k, v in params.items() if v is not None}
    return f"{BASE_URL}{path}?{urllib.parse.urlencode(q, safe=',*')}"


# ----------------------------------------------------------------------------------------------- events

@dataclass
class Event:
    id: str
    time: str
    latitude: float
    longitude: float
    depth_km: float
    magnitude: float
    magnitude_type: str
    name: str


def find_events(start: str, end: str, min_magnitude: float = 5.0, latitude: float | None = None,
                longitude: float | None = None, max_radius_deg: float | None = None) -> list[Event]:
    """Earthquakes in ESM between two dates (ISO strings, e.g. '2023-02-06')."""
    url = _url("/fdsnws/event/1/query", starttime=_iso(start), endtime=_iso(end, end_of_day=True),
               minmagnitude=min_magnitude, latitude=latitude, longitude=longitude, maxradius=max_radius_deg,
               format="text")
    text = _get(url).decode("utf-8", "replace")
    rows = list(csv.DictReader(io.StringIO(text), delimiter="|"))
    events = []
    for r in rows:
        try:
            events.append(Event(r["ev_id"], r["origin_time"], float(r["latitude"]), float(r["longitude"]),
                                float(r["depth_km"] or 0), float(r["mag_value"]), r.get("mag_type_code", ""),
                                r.get("event_name", "")))
        except (KeyError, ValueError):
            continue
    return sorted(events, key=lambda e: -e.magnitude)


def _iso(day: str, end_of_day: bool = False) -> str:
    return day if "T" in day else f"{day}T{'23:59:59' if end_of_day else '00:00:00'}"


# ----------------------------------------------------------------------------------------------- records

FLATFILE_FIELDS = ["esm_event_id", "network_code", "station_code", "location_code", "channel_code",
                   "st_latitude", "st_longitude", "epi_dist", "jb_dist", "preferred_vs30_m_s",
                   "preferred_ec8_code", "u_pga", "v_pga", "rotd50_pga", "processing_type", "quality_class"]


@dataclass
class Record:
    event_id: str
    network: str
    station: str
    location: str
    channel: str
    epi_dist_km: float | None
    jb_dist_km: float | None
    vs30: float | None
    ec8: str
    pga_u: float | None       # cm/s2, first horizontal (E / 2)
    pga_v: float | None       # cm/s2, second horizontal (N / 3)
    pga_rotd50: float | None  # cm/s2
    quality: str

    @property
    def key(self) -> str:
        return f"{self.network}.{self.station}.{self.location}.{self.channel}"

    @property
    def stronger_horizontal(self) -> str:
        """'U' or 'V': the horizontal component with the larger PGA (U = east/2, V = north/3)."""
        return "U" if (self.pga_u or 0) >= (self.pga_v or 0) else "V"


def _f(v):
    try:
        return float(v)
    except (TypeError, ValueError):
        return None


def list_records(event_id: str, max_jb_km: float | None = None, max_epi_km: float | None = None,
                 min_vs30: float | None = None, max_vs30: float | None = None, soil_class: str | None = None,
                 min_pga_cm_s2: float | None = None, quality: str = "BEST,GOOD") -> list[Record]:
    """All processed records of an event that pass the filters (from the ESM flatfile service)."""
    url = _url("/esmws/flatfile/1/query", eventid=event_id, max_joynerboore_distance=max_jb_km,
               max_epicentral_distance=max_epi_km, min_vs30=min_vs30, max_vs30=max_vs30, soil_class=soil_class,
               min_pga=min_pga_cm_s2, quality_class=quality, include_fields=",".join(FLATFILE_FIELDS))
    text = _get(url).decode("utf-8", "replace")
    out = []
    for r in csv.DictReader(io.StringIO(text), delimiter=";"):
        r = {k.lower(): (v or "").strip() for k, v in r.items() if k}
        if not r.get("station_code"):
            continue
        out.append(Record(r.get("esm_event_id") or event_id, r.get("network_code", ""), r["station_code"],
                          r.get("location_code", ""), r.get("channel_code", "HN"), _f(r.get("epi_dist")),
                          _f(r.get("jb_dist")), _f(r.get("preferred_vs30_m_s")), r.get("preferred_ec8_code", ""),
                          _f(r.get("u_pga")), _f(r.get("v_pga")), _f(r.get("rotd50_pga")), r.get("quality_class", "")))
    # one entry per station/instrument (the flatfile may list processing variants)
    unique = {}
    for rec in out:
        unique.setdefault(rec.key, rec)
    return list(unique.values())


def select_records(records: list[Record], count: int = 11, sort_by: str = "distance") -> list[Record]:
    """Pick `count` records: closest to the fault ('distance') or strongest ('pga')."""
    if sort_by == "pga":
        key = lambda r: -(r.pga_rotd50 or max(r.pga_u or 0, r.pga_v or 0))  # noqa: E731
    else:
        key = lambda r: (r.jb_dist_km if r.jb_dist_km is not None else r.epi_dist_km or 1e9)  # noqa: E731
    return sorted(records, key=key)[:count]


# ----------------------------------------------------------------------------------------------- download

def download_record(rec: Record, out_dir: str | Path, processing: str = "MP", overwrite: bool = False) -> list[Path]:
    """Download the acceleration ASCII files (all components) of one record. Returns the file paths."""
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    existing = sorted(out_dir.glob(f"{rec.network}.{rec.station}.*ACC*"))
    if existing and not overwrite:
        return existing
    # A blank location code must be omitted: ESM rejects "location=--" with HTTP 400.
    url = _url("/esmws/eventdata/1/query", eventid=rec.event_id, network=rec.network, station=rec.station,
               location=rec.location or None, channel=f"{rec.channel}?" if len(rec.channel) == 2 else rec.channel,
               format="ascii", processing_type=processing, data_type="ACC")
    blob = _get(url, timeout=300)
    if not blob.startswith(b"PK"):
        raise ESMError(f"ESM did not return a zip file for {rec.key}: {blob[:200]!r}")
    files = []
    with zipfile.ZipFile(io.BytesIO(blob)) as z:
        for name in z.namelist():
            base = Path(name).name
            if not base or base.startswith(".") or "ACC" not in base.upper():
                continue
            target = out_dir / base
            target.write_bytes(z.read(name))
            files.append(target)
    if not files:
        raise ESMError(f"The zip for {rec.key} contained no acceleration files")
    return sorted(files)


def horizontal_files(files: list[Path]) -> dict[str, Path]:
    """Map horizontal component files to 'U' (E or 2) and 'V' (N or 3). Vertical (Z) is ignored."""
    out = {}
    for f in files:
        parts = f.name.split(".")
        cha = next((p for p in parts if len(p) == 3 and p[:2].isalpha() and p[2] in "ENZ123"), "")
        if cha.endswith(("E", "2")):
            out["U"] = f
        elif cha.endswith(("N", "3")):
            out["V"] = f
    return out


def fetch_event_records(event_id: str, out_dir: str | Path, count: int = 11, components: str = "stronger",
                        sort_by: str = "distance", log=print, **filters) -> list[dict]:
    """Select, download and check records for one event.

    components: 'stronger' (one horizontal per station, the stronger one), 'both' (two records per station)
    Returns a list of {file, station, component, jb_dist_km, vs30, ec8, pga_g, ...} for the records that
    downloaded and parsed correctly. Also writes `selection.csv` and `records.yaml` into out_dir.
    """
    from .ground_motion import load

    out_dir = Path(out_dir) / event_id
    all_recs = list_records(event_id, **filters)
    if not all_recs:
        raise ESMError("No records match these filters - relax the distance / Vs30 limits.")
    log(f"{len(all_recs)} records match the filters; downloading up to {count} ...")
    chosen, results = select_records(all_recs, len(all_recs), sort_by), []
    stations_used = 0
    for rec in chosen:
        if stations_used >= count:
            break
        try:
            files = download_record(rec, out_dir)
        except ESMError as e:
            log(f"  skip {rec.key}: {e}")
            continue
        horiz = horizontal_files(files)
        comps = [rec.stronger_horizontal] if components == "stronger" else ["U", "V"]
        ok = False
        for c in comps:
            f = horiz.get(c) or next(iter(horiz.values()), None)
            if f is None:
                continue
            try:
                gm = load(f)
            except ValueError as e:
                log(f"  skip {f.name}: {e}")
                continue
            results.append({"file": str(f),
                            "name": f"{rec.network}.{rec.station} {c}", "station": rec.key, "component": c,
                            "jb_dist_km": rec.jb_dist_km, "epi_dist_km": rec.epi_dist_km, "vs30": rec.vs30,
                            "ec8": rec.ec8, "pga_g": round(gm.pga_g, 4), "dt": gm.dt,
                            "duration_s": round(gm.duration, 1)})
            log(f"  ok   {rec.key:<22} {c}  Rjb={rec.jb_dist_km if rec.jb_dist_km is not None else '?':>5} km  "
                f"Vs30={rec.vs30 or '?'}  PGA={gm.pga_g:.3f} g")
            ok = True
        stations_used += ok
    if not results:
        raise ESMError("No record could be downloaded.")
    _write_selection(results, out_dir, event_id)
    return results


def _write_selection(results: list[dict], out_dir: Path, event_id: str) -> None:
    with open(out_dir / "selection.csv", "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=list(results[0]))
        w.writeheader()
        w.writerows(results)
    lines = [f"# Records of ESM event {event_id}, downloaded {time.strftime('%Y-%m-%d')}",
             f"# Data: {CITATION}", "records:"]
    for r in results:
        lines.append(f"  - {{file: {Path(r['file']).name}, name: \"{r['name']}\"}}")
    (out_dir / "records.yaml").write_text("\n".join(lines) + "\n")
    (out_dir / "CITATION.txt").write_text(CITATION + "\n")


def write_study_config(template: str | Path, records: list[dict], out: str | Path) -> Path:
    """Copy a study config (building, site, TMD ...) and replace its `records:` with the downloaded files."""
    import yaml
    cfg = yaml.safe_load(Path(template).read_text(encoding="utf-8"))
    out = Path(out)
    base = out.resolve().parent

    def rel(f):
        p = Path(f).resolve()
        try:
            return p.relative_to(base).as_posix()
        except ValueError:
            return p.as_posix()

    cfg["records"] = [{"file": rel(r["file"]), "name": r["name"]} for r in records]
    cfg["output"] = str(Path("results") / out.stem)
    out.write_text("# Generated by `seismic-tmd esm download`\n" + yaml.safe_dump(cfg, sort_keys=False, allow_unicode=True),
                   encoding="utf-8")
    return out


__all__ = ["find_events", "list_records", "select_records", "download_record", "fetch_event_records",
           "write_study_config", "Event", "Record", "ESMError", "CITATION", "BASE_URL"]
