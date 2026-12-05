# seismic-tmd

**Earthquake response of buildings and tuned mass damper (TMD) design — TBDY 2018 ready.**

[![tests](https://github.com/kahyalar23/seismic-tmd/actions/workflows/tests.yml/badge.svg)](https://github.com/kahyalar23/seismic-tmd/actions/workflows/tests.yml)
![Python](https://img.shields.io/badge/python-3.10%2B-blue)
![License](https://img.shields.io/badge/license-MIT-green)

Give it a building (storey count, columns, floor area) and the site's seismic hazard, and it will:

1. compute the building's **natural periods and mode shapes**,
2. build the **TBDY 2018 design spectrum** for your site and **scale real earthquake records** to it,
3. **size a tuned mass damper** (mass, spring, damper, stroke; even the pendulum length and block volume),
4. run **time-history analyses with and without the TMD**, and
5. write a **self-contained HTML report** with every number and plot an engineer needs to review the design.

```bash
pip install git+https://github.com/kahyalar23/seismic-tmd
seismic-tmd run examples/istanbul_10_story.yaml          # synthetic records
seismic-tmd esm download INT-20230206_0000008 --max-jb 30 \
    --template examples/istanbul_10_story.yaml --config study.yaml   # real records
seismic-tmd run study.yaml
```

```
Building: 10-storey RC frame, Istanbul  T1 = 0.943 s
TMD: m = 77.5 t, k = 3075 kN/m, c = 111.2 kN.s/m, stroke = 1.43 m
  Peak roof displacement [m]           0.4083 ->     0.3306   (-19.0%)
  RMS roof displacement [m]            0.1086 ->     0.0895   (-17.6%)
  Max storey drift ratio [-]           0.0212 ->    0.01736   (-18.1%)
  Peak roof acceleration [g]            2.264 ->      2.078   (-8.2%)
  Peak base shear [kN]              6.202e+04 ->  5.039e+04   (-18.7%)
Report: results/istanbul_10_story/report.html
```

| Frequency response | Roof displacement history |
|---|---|
| ![](docs/img/frf.png) | ![](docs/img/roof_history.png) |
| **Records scaled to the TBDY 2018 spectrum** | **Robustness if the real building differs from the model** |
| ![](docs/img/spectra.png) | ![](docs/img/detuning.png) |

## Why this exists

Tuned mass dampers protect landmark towers (Taipei 101, Shanghai Tower) but the preliminary
question — *"would a TMD help this building, and how big would it be?"* — usually takes a commercial FE package
and a day of set-up. `seismic-tmd` answers it in seconds from a 30-line config file, using the same
methods found in structural dynamics textbooks (Chopra, *Dynamics of Structures*) and verified against
closed-form solutions.

## Features

| Area | What is implemented |
|---|---|
| Structure | Lumped-mass shear building; built from RC column sizes (cracked stiffness per TBDY), uniform, or explicit masses/stiffnesses; Rayleigh damping |
| Modal analysis | Periods, mass-normalised mode shapes, participation factors, effective modal masses |
| Ground motion | **Automatic download from ESM** (event search, station selection by distance / Vs30 / PGA), PEER NGA `.AT2`, AFAD-TADAS / ESM ASCII (single-component and older 3-column N-S/E-W/U-D files), CSV/TXT; synthetic Kanai–Tajimi records; Arias intensity, D5-95; `seismic-tmd inspect` to check a file |
| Spectra | Exact elastic response spectra; **TBDY 2018 §2.3** design spectrum with site coefficients (Tables 2.1–2.2) |
| Scaling | TBDY 2018 §2.5.2-style amplitude scaling over 0.2T₁–1.5T₁ |
| Analysis | Exact state-space time-history (any damping matrix, no numerical damping); response-spectrum analysis with **CQC** |
| TMD | Den Hartog and Warburton closed-form optima, **numerical H∞ optimisation** including structural damping and higher modes, stroke check, detuning robustness study, pendulum length, block volume |
| Output | CLI, Python API, HTML report, `results.json`, PNG figures |

## Verification

Every solver is tested against an independent closed-form result (`pytest`, 47 tests, run in CI on Python 3.10–3.13):

| Check | Reference | Tolerance |
|---|---|---|
| Uniform n-storey frequencies | ωⱼ = 2√(k/m)·sin((2j−1)π / (2(2n+1))) | 1e-10 |
| 2-storey eigenvalues | hand calculation, ω² = (3 ∓ √5)/2 | exact |
| SDOF step response | closed-form damped step response | 1e-9 |
| Harmonic steady state | dynamic amplification factor | 0.1% |
| Response spectrum | independent time-history runs; rigid limit PSA → PGA | 1e-9 / 2% |
| RSA base shear | V = m·Sa for SDOF | exact |
| TMD optimiser | Warburton (1982) optimum for an undamped primary | 1% (frequency) |
| TMD tuning | equal-peak property of the optimal FRF | 5% |
| TBDY spectrum | plateau, TA/TB, SD1/T and long-period branches, table interpolation | exact |

## Using real earthquake records

The example results above use **synthetic** records. `seismic-tmd` can fetch real ones itself from the
**Engineering Strong-Motion database (ESM, https://esm-db.eu)** — public data, no account needed:

```bash
# 1. find the earthquake
seismic-tmd esm events --start 2023-02-06 --end 2023-02-06 --min-mag 7
#    INT-20230206_0000008   2023-02-06T01:17:35   7.7   Pazarcık (Kahramanmaraş)

# 2. see which stations recorded it (distance to the fault, Vs30, PGA)
seismic-tmd esm records INT-20230206_0000008 --max-jb 30 --min-vs30 360 --max-vs30 760

# 3. download 11 records (TBDY 2018 minimum), check them and write a ready-to-run study
seismic-tmd esm download INT-20230206_0000008 --max-jb 30 --min-vs30 360 --max-vs30 760 \
    --template examples/istanbul_10_story.yaml --config study_kahramanmaras.yaml

# 4. run it
seismic-tmd run study_kahramanmaras.yaml
```

The downloader keeps the stronger horizontal component of each station (`--components both` keeps both),
skips stations that fail, does not download a file twice, and writes `selection.csv`, `records.yaml`
and `CITATION.txt` next to the records. Set `SS`, `S1` for your parcel from **AFAD TDTH**
(https://tdth.afad.gov.tr).

Files from other sources also work — AFAD TADAS ASCII (single- or three-column), PEER `.AT2`, CSV;
check them with `seismic-tmd inspect <files>`. See [`records/README.md`](records/README.md).

**Data citation:** Luzi et al. (2020), Engineering Strong Motion Database (ESM) v2.0, INGV,
https://doi.org/10.13127/ESM.2 · AFAD Turkish National Strong-Motion Network (TK),
https://doi.org/10.7914/SN/TK.

## Python API

```python
import seismictmd as st

b = st.ShearBuilding.from_frame(n_stories=10, story_height=3.0, floor_area=400,
                                columns=[{"b": 0.5, "h": 0.5, "count": 20}])
print(b.summary())

spec = st.TBDYSpectrum(SS=1.2, S1=0.35, site_class="ZC")
rsa = st.response_spectrum_analysis(b, spec)            # CQC modal analysis

gm = st.load("RSN1234.AT2")
gm, factor = st.scale_to_target(gm, spec, T1=b.modal().periods[0])

tmd, info = st.design(b, mass_ratio=0.03)              # H-infinity optimised TMD
res = st.time_history(st.attach(b, tmd), gm)
```

## Configuration file

See [`examples/istanbul_10_story.yaml`](examples/istanbul_10_story.yaml). Building types: `frame` (from column
sizes), `uniform`, `explicit` (`masses_t`, `stiffness_kN_m`, `heights`).

## Limitations

* Linear-elastic, planar shear-building model. Yielding, P-Δ, torsion and soil–structure interaction are not modelled.
* Frame stiffness from column sizes assumes rigid beams (upper bound). Use measured periods or a full FE model's
  storey stiffnesses (`explicit`) when available.
* Site coefficients are implemented from TBDY 2018 Tables 2.1–2.2; check against the official text for your project.
* TMDs are most effective against long-duration, narrow-band shaking and wind; impulsive near-fault records benefit less.
* **This is a preliminary design and teaching tool.** Final design must be carried out and signed by a licensed
  structural engineer.

## Türkçe özet

`seismic-tmd`, bir binanın deprem davranışını hesaplayan ve **ayarlı kütle sönümleyici (TMD)** tasarlayan açık
kaynak bir araçtır. TBDY 2018 tasarım spektrumu, AFAD/PEER deprem kayıtları, modal analiz, zaman tanım alanında
analiz ve otomatik HTML raporu içerir. Tüm hesaplar kapalı form çözümlerle doğrulanmıştır.

## License

MIT
