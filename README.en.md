> **Declaration: this project was developed entirely by DSV4-Flash.**

# Camera Lens Image-Plane Irradiance Simulation: Custom Ray Tracer + Open-Source Cross-Validation

[简体中文](README.md) · **English**

A **sequential ray-tracing kernel** is implemented from scratch in Python, and then used to simulate
the image-plane irradiance produced by a public general-purpose lens (Cooke triplet, f ≈ 50 mm,
NA = 0.1, covering the 135 format) at a **300 mm working distance**, imaging both a
**point source (in focus)** and a **Lambertian area source**.

The prescription, glass dispersion, paraxial quantities and all cross-checks reuse open-source
components (`opticalglass` / `rayoptics` / `optiland`). Only the "Monte-Carlo irradiance engine that
handles arbitrary directions, arbitrary weights and tens of millions of rays" is developed in-house —
exactly the capability off-the-shelf libraries do not provide.

---

## 1. Key results at a glance

| Item | Result |
|---|---|
| Lens | Cooke triplet (SK16/F2/SK16), EFL = **50.0000 mm**, F/# at infinity = **5.0000** (EPD 10 mm) |
| Working point | Object distance 300 mm (from the front vertex) → image distance **51.69 mm** (geometric best focus; paraxial 51.93 mm), magnification **m = −0.1904** |
| Image-side aperture | Paraxial NA′ = **0.0843** (working F/# = 5.93, since 300 mm is a finite conjugate); equivalent NA′ inferred from the measured irradiance = 0.0831 |
| Airy limit | First dark-ring radius **3.98 µm** (diameter 7.96 µm, λ = 550 nm) |
| Point source (in focus) | Geometric blur RMS **4.48 µm**, max 8.4 µm; only **45.3%** enclosed within the Airy radius; the diffraction best focus lies **0.30 mm in front of** the geometric best focus, Strehl = **0.35**, RMS wavefront error 0.176 λ |
| Large Lambertian source | On axis **2.1715e−2 W/m²** (= **97.3%** of the paraxial πL·sin²u′); RI **93.5%** at 0.7 field, **84.0%** at full field (21.3 mm) |
| cos⁴ law | Small-aperture limit (stop reduced to 1/5): measured RI = **74.7%**, theoretical cos⁴ = 75.4% — the small-aperture limit is reproduced with large ray counts; at full aperture RI is clearly above cos⁴ (between cos² and cos⁴) |
| Disc source (Ø150 mm) | Image-disc radius **14.207 mm** vs theoretical \|m\|·R = 14.277 mm (−0.5%); irradiance inside the disc = 96.0% of theory |
| Emission-characteristic comparison (§6.6) | Restricting the same disc to NA = 0.01: central irradiance 0.41×, total imaging power **1/519**, spot shrinks from Ø~28 mm to Ø~1.5 mm; **without the baffle, direct light carries 5.6× (Lambertian) / 8.0× (narrow-angle) the imaging power**; with the annular baffle the direct component is identically 0 |
| Validation | Analytic self-check 6/6; per-ray intersection deviation over 7 surfaces vs rayoptics **2.7e−10 µm**; EFL/F#/EPD/principal planes/spot diagram consistent with optiland (spot diagram Δ ≤ 0.05 µm) |

> One-sentence physical conclusion: at 300 mm (0.19×) this lens is **no longer diffraction-limited** —
> the axial Strehl is only 0.35, and the dominant residual is the uncorrected spherical aberration
> "borrowed" from the infinite-conjugate design; but its **illuminance uniformity** for a Lambertian
> area source is excellent: 84% relative illuminance out to the frame corner (21.6 mm), flatter than
> the ideal thin lens cos⁴ (73%).

---

## 2. Directory layout

```
LuminanceSimulate/
├─ environment.yml / requirements.txt   # conda environment (lenssim)
├─ data/cooke_triplet_f50.json          # lens prescription + provenance + stop/semi-apertures + focus record
├─ data/lenses/                         # **lens library** (converted public prescriptions: wide-angle / fisheye / Petzval / double-Gauss / projection)
│  ├─ index.json                        # index: source, f/EPD/FOV, validation deviations
│  └─ wide_angle_100fov.json …          # one JSON per prescription (schema: lenssim-lens-v1)
├─ data/spectra/*.csv                   # sample SPDs (illuminant A 2856K, F/d/C lines)
├─ data/import/                         # external model samples (Zemax .zmx / CODE V .seq) for import self-tests
├─ configs/                             # scene configuration files (YAML, can also be JSON)
│  ├─ scene_disc_emission.yaml          # disc: Lambertian vs NA=0.01 + baffle ON/OFF comparison
│  ├─ scene_illumination.yaml           # 135 full-frame large Lambertian source + lens barrel hood
│  ├─ scene_near_field.yaml             # near-field large source (Ø400 + Ø600 baffle), 2e9 rays, high precision
│  ├─ scene_defocus.yaml                # defocus slice: object at −60, receiver still at z=69.66
│  └─ scene_defocus2.yaml               # defocus 2: object at −5 (inside the focal length), receiver also at z=69.66
├─ src/lenssim/
│  ├─ glass.py       # glass dispersion (opticalglass preferred, built-in Sellmeier fallback; catalogue priority configurable)
│  ├─ system.py      # surface sequence, paraxial y-ν, entrance/exit pupil, autofocus, EPD back-solve
│  ├─ tracer.py      # sequential tracing: trace() batch driver + _trace_chunk() numpy vector kernel (reference implementation)
│  ├─ tracer_numba.py# numba jit kernel of the same physics (per-ray scalar registers, ~5x faster); engine='auto' uses it by default
│  ├─ baffle.py      # occluder geometry: annular baffle / disc / tube, line-segment interception test
│  ├─ spectrum.py    # power spectrum SPD (mono / fdc / planck / CSV) and per-ray wavelength sampling
│  ├─ sources.py     # point source, Lambertian / narrow-angle area source (pupil aiming / uniform sampling in a cone)
│  ├─ detector.py    # image-plane binning → irradiance [W/m²], counts, noise estimate, per-wavelength channels
│  ├─ simulate.py    # Monte-Carlo main loop (chunking, energy accounting, per-wavelength statistics, baffle statistics)
│  ├─ straylight.py  # analytic estimate of direct stray light (bypassing the lens to the image plane) (visible baffle)
│  ├─ scene.py       # scene-config parsing/validation → LensSystem / sources / receivers / baffles
│  ├─ analysis.py    # RMS blur, encircled energy, analytic Airy, cos⁴/cos², plane fitting
│  ├─ diffraction.py # stop-grid aiming → OPD → pupil-function FFT → diffraction PSF/Strehl (on demand)
│  └─ fileio/        # external model I/O: Zemax .zmx / CODE V .seq (__init__ / zemax / codev / _util)
├─ scripts/
│  ├─ 00_selftest.py           # analytic self-check (Snell / spherical focus / Airy / Lambertian total power / narrow-angle source)
│  ├─ 00_make_spectra.py       # generate sample SPDs in data/spectra/*.csv
│  ├─ 00_fetch_prescription.py # export the prescription from the optiland public sample (built-in constants if unavailable) + set stop/semi-apertures + focus
│  ├─ 01_validate_system.py    # paraxial criteria + rayoptics/optiland cross-validation + radiometric criteria
│  ├─ 02_point_source.py       # point-source (in-focus) irradiance + optional diffraction PSF
│  ├─ 03_area_source.py        # Lambertian area source (large area / disc) irradiance and relative illuminance
│  ├─ 04_draw_layout.py        # ray layout drawing
│  ├─ 05_make_report.py        # assemble results/report.md
│  ├─ 06_disc_emission_compare.py  # disc source: Lambertian vs NA=0.01, and baffle (direct stray light) comparison
│  ├─ 07_run_scene.py          # **generic scene runner**: read configs/*.yaml and run all combinations
│  ├─ 08_optiland_compare.py   # per-ray / irradiance comparison against optiland 0.6.3 (three aperture conventions)
│  ├─ 09_draw_optiland.py      # draw the layout with optiland's draw(), then overlay sources/baffles/receiver
│  ├─ 10_lens_library.py       # public prescriptions → data/lenses/ (format conversion + stop setting + double validation)
│  ├─ 11_conoscope.py          # conoscopic/Fourier usage: angle→radius mapping and sine-condition deviation
│  └─ 12_import_lens.py        # import Zemax .zmx / CODE V .seq → LensSystem/JSON, with import self-tests
└─ results/  # artifacts (grouped by "which script produced them", see below)
```

Each `results/` subdirectory corresponds to one script, and the output paths are hard-wired to those
subdirectories, so re-running does not scatter files back to the top level:

| Directory | Producing script | Content |
|---|---|---|
| `point_source/` | `02_point_source.py` | geometrical/diffraction PSF plots, csv, npz, summary |
| `area_source/` | `03_area_source.py` | large Lambertian and disc source maps, data, summary |
| `disc_emission/` | `06_disc_emission_compare.py` | Lambertian vs NA=0.01, baffle ON/OFF plots and direct stray-light data |
| `optiland/` | `08_optiland_compare.py` | per-ray/irradiance comparison against optiland: tables, JSON, four comparison plots |
| `layout/` | `04_draw_layout.py`, `09_draw_optiland.py` | layout plots (`fig_layout.png`, `draw_<scene>.png`) |
| `scenes/<scene name>/` | `07_run_scene.py` | one set per scene: `resolved_scene.yaml`, `run_*.npz`, `fig_*.png`, `summary.csv/md` |
| `import_selftest/` | `12_import_lens.py` | round-tripped `.zmx`/`.seq` files and the scene-hookup case; report in `import_selftest.md` |
| top level | `01`, `05` | `validation_report.md` (itemized validation record), `report.md` (overall report; images linked relatively into the subdirectories) |

---

## 3. Environment and running

```powershell
# 1) create the environment (Windows PowerShell — use ; instead of &&)
conda env create -f environment.yml
# or: conda create -n lenssim python=3.11 -y
#     conda run -n lenssim pip install -r requirements.txt

# 2) run in order
conda run -n lenssim python scripts/00_selftest.py            # analytic self-check
conda run -n lenssim python scripts/00_make_spectra.py        # generate sample SPDs (optional)
conda run -n lenssim python scripts/00_fetch_prescription.py  # generate data/*.json
conda run -n lenssim python scripts/01_validate_system.py     # cross-validation (non-zero exit on failure)
conda run -n lenssim python scripts/04_draw_layout.py         # layout plot
conda run -n lenssim python scripts/02_point_source.py --rays 4e6 --diffraction
conda run -n lenssim python scripts/03_area_source.py --rays 1.6e7
conda run -n lenssim python scripts/06_disc_emission_compare.py --rays 8e6   # emission characteristics + baffle
conda run -n lenssim python scripts/07_run_scene.py --config configs/scene_disc_emission.yaml
conda run -n lenssim python scripts/12_import_lens.py --selftest   # external model import self-test (Zemax/CODE V)
conda run -n lenssim python scripts/05_make_report.py          # assemble results/report.md
```

Common options: `--rays` (ray count),
`--spectrum mono:550|fdc|planck:2856|file:data/spectra/xxx.csv` (spectrum),
`--bin-um/--bin-mm` (bin size), `--diffraction` (enable the diffraction PSF), `--case A|B|AB`,
`--skip-small-aperture-check` (skip the cos⁴ limiting-case comparison).

---

## 4. Physical model and algorithms

### 4.1 Lens prescription and working point

The prescription comes from the open-source sample `optiland.samples.objectives.CookeTriplet`
(MIT licence, itself derived from the Zemax public sample "Cooke 40 degree field"), exported and
checked by `scripts/00_fetch_prescription.py`:

| # | R (mm) | t (mm) | Glass | Semi-aperture (mm) | Remark |
|---:|---:|---:|---|---:|---|
| 0 | 22.01359 | 3.25896 | SK16 | 8.85 | L1 front |
| 1 | −435.76044 | 6.00755 | air | 8.25 | L1 rear |
| 2 | −22.21328 | 0.99997 | F2 | 4.55 | L2 front |
| 3 | 20.29192 | 4.75041 | air | 3.80 | **aperture stop** (L2 rear surface) |
| 4 | 79.68360 | 2.95208 | SK16 | 7.10 | L3 front |
| 5 | −18.39533 | 42.20778 | air | 7.50 | L3 rear (BFD of the infinite conjugate) |
| 6 | ∞ | — | — | — | image plane |

* Glass dispersion uses the Schott catalogue from `opticalglass`; `SK16` maps to **N-SK16** in the
  current catalogue (same composition, identical nd); the script writes the resolved
  `catalogue/glass name` into the validation report.
* Each surface's "effective semi-aperture" is derived from the **full-field beam footprint + 0.5 mm
  mechanical margin** (except the stop), so the mechanical apertures introduce no extra vignetting —
  vignetting comes from the stop alone. These values are frozen in `data/cooke_triplet_f50.json`.
* All paraxial quantities are computed in-house (y-ν tracing): EFL = 50.0000, BFD = 42.4151,
  FFL = −37.3459 mm, principal planes z_P1 = 12.6541 / z_P2 = 10.3841 mm (relative to the first surface
  vertex), identical to optiland's `f2()/F1()/P1()/P2()` (see `results/validation_report.md` §2/§6).
* **300 mm focus**: paraxial prediction 51.933 mm, then a 1-D search on real rays minimising the axial
  blur RMS → **51.690 mm** (0.24 mm short of paraxial — typical spherical-aberration behaviour).

### 4.2 In-house tracing kernel (`tracer.py`)

* State: `pos(3)/dir(3)/n/opl/alive/blocked_at`, fully numpy-vectorised, processed in chunks
  (2 million rays by default) to bound memory.
* Intersection: quadratic for spheres taking the smallest positive root; planes via `(z−z₀)/d_z`;
  normals oriented against the incoming direction.
* Refraction: `D' = μD + (μcosθᵢ − cosθₜ)N̂`; a negative discriminant counts total internal reflection.
* Every surface is compared against its semi-aperture; exceeding it marks the ray "blocked" and records
  the surface index (used for vignetting statistics).
* The optical path `OPL += n·t` accumulates along the way, feeding the diffraction module's wavefront.

### 4.3 Source sampling (`sources.py`) — the key trick of this project

Naive hemisphere cosine sampling of a Lambertian area source hits the entrance pupil with a probability
of only (D/2d)² ≈ 3×10⁻⁴, which makes Monte Carlo unusable. Instead, points are sampled **uniformly by
area inside the entrance-pupil disc** and the direction is reconstructed backwards:

```
dΩ = cosθ_p · dA_pupil / r²
point source:       P_ray = I · dΩ
Lambertian source:  P_ray = L · A_src · cosθ_s · dΩ        (L in W/(m²·sr), A_src in m²)
```

The hit rate approaches 1, and each ray's weight is exactly the power it represents. The entrance pupil
is back-solved paraxially (`r_ep = r_stop/|A₀|`, `d_ep = od + B₀/A₀`); the sampling disc is then
inflated by 3% to cover real-ray pupil aberration — the excess is clipped by the actual stop
(unbiased, just a small efficiency loss).

When sampling in chunks, the area element must be normalised by the **total ray count** (`n_total`),
otherwise every chunk re-adds the full power — a trap that was caught during development by the
"total power > source power" anomaly.

**Narrow-angle source** (`emission_na=0.01`): sampling switches to the "area × solid angle" space —
points uniformly by area on the source plane, directions uniformly by solid angle inside the emission
cone, each ray carrying `L·cosθ·A·Ω/N` (divided by N **only once**).
Such sources can no longer use the "aim at the pupil" strategy (most of their light goes outside the
lens), so: the imaging component uses cone sampling (the sampling domain is restricted to the central
region that can enter the lens; rays outside cannot physically reach the pupil);
the **direct component** (bypassing the lens onto the image plane) is computed separately and
analytically by `straylight.py`, so the two are never double-counted.
By default an **opaque annular baffle** is assumed around the lens (inner hole = front-group clear
aperture), making the direct component identically 0; removing that baffle is what lets direct stray
light appear.

### 4.4 Detector and irradiance calibration (`detector.py`)

Rays are binned by their power weight into rectangular bins, `E = Σw / (Δx·Δy)`, then converted to W/m².
The per-bin ray count is kept as well, giving Poisson noise `1/√N` (annotated on the plots).
With polychromatic light (an SPD with several wavelengths) per-wavelength channels are accumulated too,
and `to_npz()` writes separate irradiance maps such as
`irradiance_486.1nm / _587.6nm / _656.3nm`, so chromatic differences can be inspected directly.

### 4.5 Spectrum (`spectrum.py`)

`Spectrum` stores a (wavelength, weight) table; weights are normalised and wavelengths are drawn
according to weight, with each ray carrying its own λ through the system — so dispersion is
"native". Presets: `mono:550` (default/validation), `fdc` (F/d/C three lines),
`planck:2856` (approximating illuminant A), `file:xxx.csv` (any two-column SPD).

### 4.6 Diffraction PSF (`diffraction.py`, on demand)

1. Take an N×N Cartesian grid on the **aperture-stop plane**;
2. Iterate with a "numerical Jacobian + Newton" scheme to correct the launch direction so each ray hits
   its grid point exactly (only x/y are matched; the spherical sag is not involved);
3. Trace to the image plane, take the OPL, subtract the least-squares plane (piston + tilt) to get the OPD;
4. Pupil function `P = A·exp(−i2πOPD/λ)`, `PSF = |FFT2(P)|²`; the grid is mapped to the exit pupil
   paraxially (`r_xp/r_stop`), image-plane sampling `Δx = λ·z_ref/(N·Δp)`;
5. Scan the image distance and take the **maximum-Strehl** position as the "diffraction best focus",
   to be compared with the geometric best focus.

---

## 5. Validation (four layers, `results/validation_report.md`)

| Layer | Content | Result |
|---|---|---|
| Analytic self-check | Planar refraction Snell + optical path; single spherical-surface focus vs `n'R/(n'−n)`; ideal circular-aperture Airy (83.8% encircled radius vs 0.61λ/NA); Lambertian total power vs `L·A·π·sin²θ`; narrow-angle source (NA = 0.01/0.05) vs `πL·sin²(min(emission cone, aperture angle))` | **6/6 passed**: errors 0 / 1e−9 mm / −1.2% / 0.15% / +1.0% / +2.1% |
| Same-engine cross-check | Intersections of the same physical ray (object point → entrance pupil → image plane) on 7 surfaces, compared with `rayoptics` | maximum deviation **2.7e−10 µm** |
| Independent engine (first order) | EFL / F# / EPD vs `optiland` | 49.9998 vs 50.0000, 5.0000 vs 5.0000, 10.0000 vs 10.0000 |
| Independent engine (rays) | 6 rays at the infinity conjugate, pupil 0–0.95, image-plane y vs `optiland` | maximum deviation **0.074 µm** |
| Independent engine (spot) | RMS radius on the same hexagonal polar set (90 rays) | 0°: 4.36/4.37, 14°: 12.22/12.22, 20°: 11.15/11.10 µm (optiland/in-house, Δ ≤ 0.05 µm) |
| Independent engine (image height) | 20° chief-ray image height | \|18.1349\| vs \|18.1350\| mm (0.1 µm difference) |
| Physical criteria | EFL = 50 ± 0.5 mm; F/# = 5 ± 0.05; 20° image height vs \|m\|·h | all pass (image height −0.77%) |
| Radiometry (on axis) | On-axis irradiance vs `πL·sin²u′` | −2.6% (criterion ±3%; equivalent NA′ = 0.0831 vs paraxial 0.0843) |
| Radiometry (cos⁴) | Small-aperture limit (stop at 1/5), RI at r = 15 mm vs `cos⁴θ` | 85.9% vs 85.5%, **+0.5%** (criterion ±5%) |

> The only item "outside its criterion" is: at full aperture the relative illuminance differs from
> cos⁴ by 9 percentage points (94.6% vs 85.5% at 15 mm).
> This is not an implementation error — the same code reproduces cos⁴ exactly once the stop is reduced
> to 1/5 (+0.5%, see the table above).
> cos⁴ itself is a **small-aperture approximation**; at NA = 0.1 the exit pupil subtends a large solid
> angle, so the fall-off is naturally flatter. See §6.4 for details.

---

## 6. Results and interpretation

### 6.1 Layout (`results/layout/fig_layout.png`)

![Layout](results/layout/fig_layout.png)

Full-field fans plus a magnified lens view; the stop sits on the rear surface of the negative element,
and all three elements are spherical.

### 6.2 Point source (in focus, `results/point_source/point_source_geom.png` + `.csv` / `point_source_profile.csv`)

* 2×10⁶ rays sampled, 91.6% reach the image plane; power aimed at the entrance pupil 8.585e−4 W
  (I = 1 W/sr), 91.6% of which lands inside the ±20 µm window.
* **Geometric blur**: RMS 4.48 µm, maximum 8.40 µm; peak irradiance 4.37e7 W/m².
* Inside the Airy radius (3.98 µm) only **45.3%** is enclosed (ideal: 83.8%), showing that the blur
  already exceeds the diffraction spot — the inevitable consequence of "using an infinity design at
  0.19×" (uncorrected spherical aberration).

![Point source](results/point_source/point_source_geom.png)

### 6.3 Point source (diffraction, `--diffraction`, `results/point_source/point_source_diffraction.png`)

* Exit pupil z = 9.22 mm, radius 5.117 mm, z_ref = 60.14 mm → back-solved Airy radius 3.95 µm
  (consistent with the analytic 3.98 µm).
* The Strehl scan finds the **diffraction best focus 0.30 mm in front of** the geometric best focus
  (51.39 mm), where Strehl = **0.351** and the RMS wavefront error is **0.176 λ**.

![Diffraction](results/point_source/point_source_diffraction.png)

> Interpretation: minimum geometric RMS (packing the rays' "energy centroid" tightest) and maximum
> Strehl (flattening the wavefront) do not coincide; this is typical when third-order spherical
> aberration dominates. For large-aperture imaging assessment, Strehl/MTF best focus should be used.

### 6.4 Large Lambertian source (`results/area_source/area_source_large_map.png`)

A 260×200 mm source fills the frame, L = 1 W/(m²·sr), detector = 36×24 mm, 0.25 mm bins, 1.6×10⁷ rays.

| Quantity | Measured | Reference |
|---|---|---|
| On-axis irradiance | **2.1715e−2 W/m²** | πL·sin²u′ = 2.2328e−2 (paraxial), **97.3%** |
| Equivalent image-side NA′ | 0.0831 | paraxial 0.0843 (difference from the real pupil edge/aberrations) |
| Relative illuminance at 0.7 field (15.1 mm) | **93.5%** | cos⁴ = 84.8%, cos² = 92.1% |
| Relative illuminance at full field (21.3 mm) | **84.0%** | cos⁴ = 73.0%, cos² = 85.4% |
| min/max inside the frame | 79.8% | corners suffer mild vignetting (outside the ±20° design field) |
| Small-aperture control (stop at 1/5, NA′ = 0.017) | **74.7%** | cos⁴ = 75.4% — the small-aperture limit is reproduced |

![Large source](results/area_source/area_source_large_map.png)

> Interpretation: **cos⁴ is a small-aperture approximation**. Reducing the stop to 1/5 puts the
> measured relative illuminance almost exactly on the cos⁴ curve (74.7% vs 75.4%); at full aperture
> (NA′ = 0.084) the exit pupil spans a large solid angle and the fall-off is clearly flatter,
> lying between cos² and cos⁴.
> So "relative illuminance = cos⁴" **underestimates by about 11 percentage points** at 20° frame
> angle for this f/5 lens.

### 6.5 Disc Lambertian source (`results/area_source/area_source_disc_map.png`)

A Ø150 mm source imaged at 0.19×:

* Mean irradiance inside the image disc **2.144e−2 W/m²** (96.0% of the paraxial theory).
* 50% radius of the image disc **14.207 mm**, theory |m|·R_src = **14.277 mm** (−0.5%).
* Irradiance is flat inside the disc (slightly darker at the edge, consistent with the relative
  illuminance trend); the edge transition completes within the 0.05 mm binning + ring-average scale.

![Disc source](results/area_source/area_source_disc_map.png)

### 6.6 Emission characteristics of the disc source: Lambertian vs NA = 0.01, and the baffle around the lens

`scripts/06_disc_emission_compare.py` uses the same Ø150 mm disc (L = 1 W/(m²·sr), at 300 mm) and
replaces the emission with "light only inside a cone of half angle asin(0.01) = 0.573°", explicitly
comparing **with and without the baffle**.
Baffle model: an opaque annular plate around the lens, inner hole = front-group clear aperture 8.85 mm.

| Condition | Imaging component | Direct stray light (no baffle) | Direct / imaging power |
|---|---|---|---|
| Lambertian (all directions) | centre 2.187e−2 W/m², total power 1.245e−5 W, image disc R50 10.11 mm | centre 3.46e−2, frame mean 8.09e−2 W/m², total power 6.99e−5 W | **5.6×** |
| Narrow angle NA = 0.01 | centre 8.86e−3 W/m² (0.41×), total power 2.40e−8 W (1/519), spot R50 706 µm / R80 1010 µm | centre **0** (inside the lens shadow), mean 2.22e−4 W/m², total power 1.92e−7 W | **8.0×** |

* **Emission differences**: at the narrow angle only the central ±8.3 mm of the source can enter the
  lens, and the image shrinks from a Ø28 mm disc to a Ø~1.5 mm bright spot; the central irradiance
  only drops to 0.41× (because the image is smaller and the energy more concentrated), but the
  **total imaging power is only 1/519**.
  In other words, "more concentrated light" does not mean "a brighter image plane" — what matters is
  how much light actually enters the pupil.
* **Role of the baffle**: the annular plate zeroes the direct component completely (direct power = 0).
  Without it the direct light carries 5.6× the imaging power (Lambertian) / 8.0× (narrow angle), and
  the image would be completely swamped.
* **A verifiable geometric signature**: the image-plane centre of the narrow-angle source falls inside
  the **lens's own shadow** (no direct light within a radius of ≈8.9 mm), and only the periphery is
  covered by direct light — exactly the result of the "does the line segment cross the lens clear
  aperture" criterion in `straylight.py`.

![Emission comparison](results/disc_emission/disc_emission_image.png)

![Baffle effect](results/disc_emission/disc_emission_baffle.png)

![Baffle layout](results/disc_emission/disc_emission_baffle_layout.png)

### 6.7 Near-field large source: Lambertian / NA = 0.01 / azimuthal asymmetry (`configs/scene_near_field.yaml`)

Both the disc and the baffle are enlarged far beyond the image plane, and the source is moved to
**60 mm** in front of the lens (m = −2.21, image distance 152.8 mm, image plane at z = 170.7 mm):
Ø400 disc + Ø600 annular baffle (inner hole = front-group 8.85 mm), receiver still 36×24.

**High-precision version**: **2×10⁹ rays** per group (100× the earlier run), 0.05 mm pixels (720×480),
8 processes + numba kernel, about 20 minutes for the 4 groups. About 1500 rays per pixel → 2.6%
statistical noise (NA = 0.01 group: ~9200 rays / 1.0%).

| Emission | Imaging centre W/m² | Imaging peak W/m² | Imaging power W | Left-right asymmetry | Direct stray light |
|---|---|---|---|---|---|
| (1) Lambertian | **3.031e−3** (theory πL·sin²u′ = 3.14e−3) | 3.152e−3 | **2.6051e−6** | −0.0% | 0 |
| (2) NA = 0.01 (half angle 0.573°) | **6.446e−5** (theory 6.45e−5) | 6.525e−5 | **2.3963e−8** (1/109) | −0.0% | 0 |
| (3) dipole `1+sinθcosφ` (physical) | 3.035e−3 | 3.434e−3 | **2.6051e−6** (identical to Lambertian) | **+11.3%** | 0 |
| (4) dipole `1+0.9cosφ` (non-physical, exaggerates the effect) | 3.032e−3 | 5.723e−3 | 2.6051e−6 | **+106.5%** | 0 |

* **Lambertian**: the image plane (the image of the 16×11 mm source area into 36×24) is uniformly
  illuminated, the centre value agrees with `πL·sin²u′` (u′ from the 5 mm entrance-pupil radius /
  71.5 mm and m), and the baffle zeroes the direct light.
* **NA = 0.01**: only the central small region the stop can capture (|r| of a few mm) is imaged;
  a **Ø≈22 mm bright disc** appears on the image plane (the disc in figure 2) with everything outside
  dark; the central irradiance drops to 1/47 of the Lambertian case and the total imaging power to 1/109.
* **Azimuthal dipole (physical)**: the total power is **exactly the same** as Lambertian
  (2.604e−6 W — the azimuthal average cancels), the centre value too, but **+11.2%** left-right
  asymmetry appears — the measurable signature of a non-rotationally-symmetric emission. The amplitude
  is only in the tens of percent because the source faces the lens and the light travelling towards it
  has θ of only 5°–7° (sinθ ≈ 0.1); any physically reasonable distribution must converge to a constant
  as θ→0.
* **Idealised dipole**: using `expr: "1 + 0.9*cos(phi)"` (φ dependence that does not vanish with θ,
  non-physical) amplifies the effect to +106%, proving that the engine can handle an arbitrary L(θ,φ);
  total power is still conserved.

![Near-field overview](results/scenes/near_field_big_source/fig_overview.png)

![Dipole (physical)](results/scenes/near_field_big_source/fig_3_dipole.png)

![Dipole (idealised)](results/scenes/near_field_big_source/fig_4_dipole_ideal.png)

### 6.8 In-house engine vs optiland 0.6.3: near-field four-source comparison (`scripts/08_optiland_compare.py`)

The same sampled rays are fed into the in-house numba kernel and into optiland (`RealRays` +
`Optic.surfaces.trace`); the geometry is rebuilt surface by surface from the in-house prescription
(including mechanical semi-apertures and the stop), and the image distance/plane position are identical.

| Source | in-house alive | optiland alive | common alive | image hit max｜Δ｜ | rms | E centre (in-house) | E centre (optiland, same aperture) | E centre (optiland, native aperture) |
|---|---|---|---|---|---|---|---|---|
| 1 Lambertian | 92.5% | 100% | 92.5% | 0.16 µm | 0.10 µm | 3.0410e−3 | **3.0410e−3** | 3.3756e−3 (**+11.0%**) |
| 2 NA = 0.01 | 71.1% | 100% | 71.1% | 0.15 µm | 0.10 µm | 6.3571e−5 | 6.3595e−5 | 6.3595e−5 (+0.04%) |
| 3 dipole (physical) | 92.5% | 100% | 92.5% | 0.16 µm | 0.10 µm | 3.0445e−3 | **3.0445e−3** | 3.3796e−3 (+11.0%) |
| 4 dipole (idealised) | 92.5% | 100% | 92.5% | 0.16 µm | 0.10 µm | 3.0976e−3 | **3.0976e−3** | 3.4378e−3 (+11.0%) |

Three conclusions:

1. **The tracing itself is equivalent**: maximum image-plane deviation 0.16 µm (near-field large angles +
   optiland using the Hikari catalogue for F2/SK16, Δn ≈ 1e−6); with "the same rays + the same aperture
   criterion", the image-plane irradiance agrees to **four significant digits**.
2. **The difference is who clips the light**: handing the ray bundle straight to `Optic.surfaces.trace`
   leaves optiland **not clipping the mechanical apertures** (alive is always 100%), making the
   irradiance 11% higher (for the narrow-angle source the beam is already thin, so only 0.04%).
   To use optiland's vignetting you must go through its "field + pupil" high-level API (vignetting
   factors are per-field approximations), whereas our criterion is per-ray, per-surface.
3. **optiland's killer gap is the "scene"**: 0.6.3 already has `nonsequential` (`ExtendedSource` /
   `IrradianceDetector` / `AnnularPlaneGeometry` / BSDF / ghost), but
   `sequential_to_nonsequential` fails outright on this Cooke triplet
   (`NonWatertightVolumeError`: thin meniscus elements cannot be assembled into a watertight solid);
   source angular distributions only support "aperture shape + half-angle cone" and cannot express
   `L(θ,φ)=1+sinθcosφ`.

Figures: `results/optiland/optiland_compare_layout_optiland.png` (optiland's own `draw()` ray plot),
`results/optiland/optiland_compare_layout_ours.png` (our Ø400 disc + Ø600 baffle layout),
`results/optiland/optiland_compare_maps.png` (irradiance maps under the three aperture conventions),
`optiland_compare_profile.png`.

### 6.9 Defocus slice: object at z = −60, receiver still at the 300 mm image plane (z = 69.66)

The lens is **not refocused** (still focused for 300 mm, image distance 51.6898 mm) and the source is at
z = −60: the conjugate image plane for od = 60 is actually at **z = 170.74**, so the detector at
z = 69.66 slices through the converging beam mid-way, with an effective magnification of only
**−0.826** (not the in-focus −2.207). The disc is Ø60 (covering the ±21.8 mm field) and the baffle
outer diameter only needs 25 mm.

| Source | E centre W/m² | Peak W/m² | Imaging power W | Left-right asymmetry | Lit pixels | Direct (mean/power) |
|---|---|---|---|---|---|---|
| (1) Lambertian | 2.179e−2 | 2.257e−2 | 1.7891e−5 | −0.0% | 100% | 2.23e−5 / 1.93e−8 W |
| (2) NA = 0.01 | 4.928e−3 | 8.804e−3 | 2.3976e−8 (1/746) | −0.0% | **0.9%** | 0 |
| (3) dipole `1+sinθcosφ` | 2.181e−2 | 2.642e−2 | 1.7892e−5 | **+29.1%** | 100% | 2.23e−5 / 1.93e−8 W |
| (4) dipole `1+0.9cosφ` (non-physical) | 2.183e−2 | 4.244e−2 | 1.7892e−5 | **+131.5%** | 100% | 2.23e−5 / 1.93e−8 W |

* **Defocus does not change "how much light enters", only "where it lands"**: the Lambertian centre
  irradiance, 2.18e−2, is the same order as the in-focus case, but the spot changes from a "Ø22 mm
  image" into a blur covering the whole frame.
* **NA = 0.01 becomes a small bright point** (Ø≈2.5 mm, only 0.9% of the pixels): the narrow cone is
  nearly collimated light converging at z≈60.2 (the back focal plane), while the detector is at 69.66
  (9.5 mm past it) → a small just-past-focus blur; total power is only 1/746.
* **The dipole asymmetry is "amplified"**: the slice widens the field from ±8 mm to ±22 mm, so the
  light travelling towards the lens has a larger θ (sinθ up to 0.34), and the left-right asymmetry
  grows from +11.3% in focus to **+29.1%**; the idealised dipole reaches +131.5%.
  The dark spot at the centre in row (4) is exactly the product of `1+0.9cosφ` not converging as θ→0,
  which proves by contradiction that a real source must converge with θ.
* **Quantitative rule for the baffle outer diameter**: the direct-light landing point at z = 0 is
  \(r_0 = 0.537 h + 0.463 y\), and with h_max = 30, y_max = 18 one needs \(r_{out} \ge 24.5\) mm.
  This case uses exactly 25 mm, right at the boundary, so grazing corner source points still leak
  **0.1%** of direct light (2.2e−5 W/m²); raising it to 30 mm zeroes it.

![Defocus slice overview](results/scenes/defocus_slice_z69/fig_overview.png)

**Layout** (optiland `draw()` draws the lens and rays; we overlay the Ø60 source disc, the Ø25 baffle
and the receiver):
at the receiver plane z = 69.66 the beam blur of each field is marked with a "⊏" bracket —
**≈5.7 mm at ±18 mm field** — this is what "defocus" looks like in the layout (the conjugate image
plane is at 170.74, still 101 mm away).

![Layout (this scene)](results/scenes/defocus_slice_z69/layout_rays.png)

![Layout (optiland draw)](results/layout/draw_defocus_slice_z69.png)

### 6.10 Conoscopic / Fourier usage: a public wide-angle lens as a conoscope (`scripts/11_conoscope.py`)

No public prescription is labelled "conoscopic" in the lens library (see the survey in §7.10), but
**wide-angle/fisheye lenses working at their front focal plane are conoscopes by construction** —
they satisfy the sine condition to control distortion. With `wide_angle_100fov` (f = 0.6563 mm,
design field ±50°) the measured "angle → radius" mapping is:

| θ | measured y′ | \(f\sin\theta\) | \(f\tan\theta\) |
|---|---|---|---|
| 10° | 0.114 mm | 0.114 mm | 0.116 mm |
| 20° | 0.224 mm | 0.224 mm | 0.239 mm |
| 30° | 0.327 mm | 0.328 mm | 0.379 mm |
| 34° (largest angle transmitted by this model) | 0.369 mm | 0.367 mm | 0.443 mm |

* **Deviation from \(f\sin\theta\): −0.12% … +1.92%**; the same points deviate from \(f\tan\theta\) by
  −15.5% … −0.18%.
  → This public wide-angle prescription **works as a conoscope up to 34°**, where the radius is a linear
  scale for NA (error < 2%).
* Beyond 34° the chief rays are clipped by the stop edge: this prescription has no mechanical apertures,
  and the stop was back-solved from the reference EPD (0.164 mm), so extreme angles suffer pupil
  aberration; a real conoscope would be designed with a stop for the maximum field.
* The back-focal-plane irradiance (with a Ø78 mm Lambertian disc 65.6 mm in front) shows the standard
  conoscopic pattern.

![Conoscopic mapping](results/conoscope_wide_angle_100fov.png)

### 6.11 Defocus 2: the emitting disc moved to z = −5 (`configs/scene_defocus2.yaml`)

Same receiver (z = 69.66), but the Ø30 emitting disc is moved from −60 mm to **−5 mm** (far less than
f = 50 mm). The object is now inside the focal length, so the outgoing light is still **diverging**
(the paraxial image plane is at z = −16.9, a virtual image) and no image forms at all.

| Source | E centre W/m² | Peak W/m² | Imaging power W | Left-right asymmetry | Lit pixels | Landed in frame | Receiver blur |
|---|---|---|---|---|---|---|---|
| (1) Lambertian | 2.171e−2 | 2.276e−2 | 1.7892e−5 | −0.0% | 100% | **20.6%** | **≈25.4 mm** |
| (2) NA = 0.01 | 4.918e−3 | 8.683e−3 | 2.3977e−8 | −0.0% | **1.0%** | 86.5% | Ø≈2.5 mm small spot |
| (3) dipole `1+sinθcosφ` | 2.198e−2 | 2.635e−2 | 1.7901e−5 | **+29.1%** | 100% | 20.6% | ≈25.4 mm |
| (4) dipole `1+0.9cosφ` | 2.183e−2 | 4.275e−2 | 1.7890e−5 | **+131.5%** | 100% | 20.6% | ≈25.4 mm |

**The most noteworthy point: the central irradiance is almost identical to the od = 60 defocus slice
(2.171e−2 vs 2.179e−2, a 0.4% difference).** The reason is **pupil limitation** rather than
object-distance limitation: with the receiver fixed, the effective pupil seen from that plane is fixed
(further limited by the mechanical apertures to ≈3.5 mm radius in this system); as long as the source
fills the pupil, \(E=\pi L\sin^2u'_{\rm eff}\) holds regardless of object distance.
What the object distance changes is **blur** and **the fraction landing in the frame**:

* Blur: 5.7 mm (od = 60) → **25.4 mm** (od = 5), already exceeding the 12 mm half-height of the frame;
* Power landing on 36×24: 45.8% → **20.6%** (nearly 80% of the light is pushed out of the frame);
* The dipole asymmetry is unchanged (+29.1%): the visible angular range is still set by the pupil,
  independent of object distance;
* The NA = 0.01 bright spot also keeps almost the same position and size (still the just-past-focus
  blur near the back focal plane, 1.0% of the pixels).

![Defocus 2 overview](results/scenes/defocus2/fig_overview.png)

![Defocus 2 layout](results/scenes/defocus2/layout_rays.png)

---

## 7. Scene configuration files (change the emitting surface / lens / baffles / receiver yourself)

`configs/*.yaml` declaratively describes one simulation; `scripts/07_run_scene.py` parses and runs it.
`src/lenssim/scene.py` is the parser, and validation failures raise immediately (parameters are never
silently wrong).

```powershell
conda run -n lenssim python scripts/07_run_scene.py --config configs/scene_disc_emission.yaml
conda run -n lenssim python scripts/07_run_scene.py --config configs/scene_disc_emission.yaml --check   # parse only
conda run -n lenssim python scripts/07_run_scene.py --config ... --rays 2e6 --no-figures
conda run -n lenssim python scripts/07_run_scene.py --config ... --set lens.scale=2 --set simulation.seed=7
# for large ray counts always go parallel (about 0.55 Mrays/s single-threaded; 8–10 processes on 12 cores):
conda run -n lenssim python scripts/07_run_scene.py --config configs/scene_near_field.yaml --workers 8
```

> Rendering speed: sequential tracing is **memory-bandwidth bound** ((N,3) float64 temporary arrays);
> the numpy kernel runs at about 0.53 Mrays/s per core. Two acceleration paths are built in:
> * **numba kernel** (`tracer_numba.py`, `simulation.engine: numba` or `--engine numba`, the default
>   under `auto`): per-ray scalar registers, no temporary arrays; trace 0.59 → **3.05 Mrays/s (5.2×)**,
>   end-to-end 0.53 → **1.49 Mrays/s (2.8×)**;
>   ray-for-ray equivalent to the numpy version (alive/blocked identical, alive rays max|Δhit| = 9.6e−14 mm).
> * **Multiple processes** (`--workers N`): split the total ray count across N processes, each writing its
>   own power map, then sum (weights normalised by the total, so results match the single-process run).
> Measured on a 12-core machine the parallel efficiency is about 6.9 cores: 2×10⁹ rays/group take
> 31 minutes with the numpy kernel, but only **about 5 minutes** with numba + 8 processes.

Coordinates: mm / nm; the first lens surface vertex is at z = 0, light travels along +z; the emitting
surface is usually at z = −object distance, the receiver usually `z: auto` (= the lens image plane).

### 7.1 Top-level fields

| Field | Description |
|---|---|
| `name` | scene name, determines the output directory `results/scenes/<name>/` |
| `spectrum` | `mono:550` / `fdc` / `planck:2856` / `file:data/spectra/xxx.csv` |
| `lens` | the lens (see 7.2) |
| `baffles` | list of baffles (see 7.3), may be empty |
| `sources` | list of emitting surfaces (see 7.4) |
| `receivers` | list of receivers (see 7.5) |
| `runs` | combination list (see 7.6); omitted = all source × receiver |
| `simulation` | `rays` / `chunk` / `seed` / `direct_light` / `inflate` / `direct_samples` |

### 7.2 `lens`

| Key | Description |
|---|---|
| `prescription` | prescription file (relative to the config file); e.g. `../data/cooke_triplet_f50.json` |
| `surfaces` | alternatively an inline surface table (advanced): `[{radius, thickness, glass, semi_aperture, is_stop}, ...]`, the image plane is appended automatically |
| `scale` | scale the whole system to another focal length (radii/thicknesses/apertures/object distance scale together) |
| `stop.diameter` | stop **physical diameter** (mm); `stop.epd` back-solves from the infinite-conjugate EPD |
| `focus.object_distance` | object plane to first surface vertex (mm) |
| `focus.mode` | `none` (use the prescription image distance) / `paraxial` / `geometric_best` / `diffraction_best` (max Strehl) |
| `focus.image_distance` | pin the image distance directly; takes precedence over `mode` |

### 7.3 `baffles`

| Key | Description |
|---|---|
| `type` | `annulus` (plate with a hole) / `disc` (solid disc baffle) / `tube` (barrel, lens hood) |
| `name` | name, appears in the "blocked by baffle" statistics of `summary.md` |
| `z` | plane of annulus/disc (mm, relative to the first surface vertex; `auto` = image-plane position) |
| `r_inner` | clear radius: rays with `r < r_inner` pass (`auto` = front-group clear aperture) |
| `r_outer` | outer radius; light beyond it passes around the plate (default ∞) |
| `z_start` / `z_end` | `tube` only: axial extent of the cylindrical inner wall |

Semantics: `annulus` blocks `r_inner < r < r_outer`; `disc` is equivalent to `r_inner=0`;
`tube` blocks rays intersecting the cylinder of radius `r_inner`. **All baffles are opaque and
non-reflective**, decided by "is the segment intercepted" in sequential tracing (`baffle.py`);
turning them off (`runs[].baffles: false`) makes that light count as direct stray light in `straylight.py`.

### 7.4 `sources`

| Key | Description |
|---|---|
| `type` | `disc` / `rect` / `point` |
| `diameter` / `size` | disc diameter, or rectangle `[width, height]` (mm) |
| `z` | source-plane position (mm, `auto` = −object distance) |
| `radiance` | radiance L, W/(m²·sr) (`point` uses `intensity`, W/sr) |
| `emission` | `lambertian` (all directions) / `{na: 0.01}` (emits only inside the cone of half angle asin(NA)) / `{pattern: name, k: value}` / `{expr: "1+0.9*cos(phi)"}` (arbitrary L(θ,φ)) |
| `domain_radius` | sampling-domain radius (mm); `auto` computes it only in `na` mode; affects statistical efficiency only, rays outside cannot reach the lens |

`emission.pattern` presets (`L(θ,φ) = radiance · f(θ,φ)`, θ from the source-plane normal, φ from +x):

| Name | f(θ,φ) | Description |
|---|---|---|
| `azimuth_dipole` | `1 + k·sinθ·cosφ` | bright on one side, dark on the other; total power still = Lambertian (azimuthal average cancels) |
| `azimuth_quadrupole` | `1 + k·sin²θ·cos2φ` | bright/dark diagonally |
| `cosine_power` | `cos^k θ` | rotationally symmetric but non-Lambertian (e.g. the narrow distribution of an LED) |
| `elliptical` | `1 + k·sin²θ·cos²φ` | different weights along two azimuths |
| `expr` | arbitrary expression | variables `theta`, `phi` (radians), `k`, `pi`; `sin/cos/exp/sqrt/...` available |

> Note: any **physically reasonable** angular distribution must return to a constant as θ→0 (there is
> no "azimuth" straight ahead), so when a near-field source faces the lens, dipole-type distributions
> can only produce differences of order ±(k·sinθ); `expr` can express the non-physical
> `1+0.9*cos(phi)` to exaggerate the effect, for engine validation only.

### 7.5 `receivers`

| Key | Description |
|---|---|
| `z` | `auto` = the lens image plane; a number moves the image plane to that z for this run (equivalent to changing the back focal distance) |
| `size` | `[width, height]` (mm), centred on the optical axis; or `half_width` for a ±r square window |
| `center` | `[cx, cy]`, default `[0, 0]` |
| `bin` | bin size (mm), sets pixel size and statistical noise |

### 7.6 `runs`

```yaml
runs:
  - {source: disc_lambertian, receiver: full_frame, label: lambert_baffled}
  - {source: disc_lambertian, receiver: full_frame, baffles: false, label: lambert_no_baffle}
```

`baffles: false` removes the baffles **for this run** (for direct stray-light comparison); `label`
determines the figure/data file names.

### 7.7 Artifacts

Under `results/scenes/<name>/`: `resolved_scene.yaml` (with the actual values behind every `auto`, for
reproduction), `summary.csv` / `summary.md` (centre irradiance, peak, power, direct/imaging ratio,
fraction blocked by baffles per run), `run_<label>.npz` (imaging and direct irradiance maps),
`fig_<label>.png`, `fig_overview.png`.

> Note: YAML 1.1 reads `1.0e6` as a string; `scene.py` works around it, but writing `6000000` in the
> config is safer.

### 7.8 Three ready-made examples

* `configs/scene_disc_emission.yaml`: the same Ø150 mm disc emitting Lambertian vs NA = 0.01, each run
  once with baffles ON / OFF, reproducing the comparison in §6.6 (measured: Lambertian direct/imaging =
  5.61×, narrow angle 8.12×; with baffles ON the direct component is identically 0).
* `configs/scene_illumination.yaml`: a 260×200 mm large Lambertian source + annular baffle + barrel hood,
  producing a 135 full-frame irradiance map (centre 2.181e−2 W/m², consistent with §6.4; the barrel
  additionally blocks 5764 out-of-field stray rays).
* `configs/scene_near_field.yaml`: **near-field large source** (Ø400 disc 60 mm in front of the first
  vertex + Ø600 baffle, both far larger than the 36×24 image plane), comparing Lambertian / NA = 0.01 /
  azimuthal dipole, see §6.7.
* `configs/scene_defocus.yaml`: **defocus slice** (object at −60, lens not refocused, receiver still at
  z = 69.66 = the 300 mm image plane), Ø60 disc, baffle outer diameter 25 mm, see §6.9.

### 7.9 Layout visualisation: delegated to optiland by default (`09_draw_optiland.py`)

```powershell
conda run -n lenssim python scripts/09_draw_optiland.py --config configs/scene_defocus.yaml
conda run -n lenssim python scripts/09_draw_optiland.py --config configs/scene_near_field.yaml --num-rays 7
# to put the layout straight into the scene folder (next to run_*.npz / summary.md):
conda run -n lenssim python scripts/09_draw_optiland.py --config configs/scene_defocus.yaml `
    --out scenes/defocus_slice_z69/layout_rays
# to inspect how the elements are drawn (only z∈[0,22], vertical axis ±11):
conda run -n lenssim python scripts/09_draw_optiland.py --config configs/scene_defocus2.yaml `
    --zoom 0,22 --out layout/lens_zoom_cooke
```

**Three pitfalls you must know about** (all encountered):

1. `draw()` requires a **finite object distance** — the object-surface thickness must not be `inf`,
   otherwise it reports "Object surface is at infinity";
2. **the pupil must be set first** — `set_aperture('EPD', 10)`, otherwise "No aperture is defined";
3. **each surface's mechanical aperture must be written into `surface.aperture`** —
   `add(..., semi_aperture=8.85)` is **silently ignored** by optiland, and setting the `s.semi_aperture`
   attribute alone does not affect drawing (the drawing/info panel read `surface.aperture.r_max`).
   The correct form:

   ```python
   from optiland.physical_apertures import RadialAperture
   s.aperture = RadialAperture(r_max=8.85)
   s.semi_aperture = 8.85        # set both, figure and info agree
   ```

   Miss this, and `draw()` draws the elements as **unbounded blocks** (looking like a different lens);
   magnified check: `results/layout/lens_zoom_cooke.png` (front group 8.85→8.25, middle biconcave
   4.55→3.80, rear group 7.10→7.50).

> By the way: **this aperture only affects drawing, not the simulation** — optiland's
> `Optic.surfaces.trace(rays)` does not clip mechanical apertures even with a `RadialAperture` set
> (measured alive is always 100%), so the §6.8 conclusion (we clip, optiland does not, 11% apart) is
> unaffected.

Division of labour and rationale:

| Element | Who draws it | Why |
|---|---|---|
| Lens cross-section, pupil rays, mechanical apertures, 3D view | **optiland `Optic.draw()`** | mature; apertures/fields/vignetting all handled, no need to maintain it ourselves |
| Surface-source disc, annular baffle/barrel, receiver position, defocus annotation | matplotlib overlay | optiland's **sequential** model cannot express these non-sequential elements |

Two pitfalls to know: `draw()` requires a **finite object distance** (the object-surface thickness must
not be `inf`, otherwise "Object surface is at infinity") and a **set pupil**
(`set_aperture('EPD', 10)`, otherwise "No aperture is defined"). The script converts the receiver z into
optiland's last-surface thickness and uses the measured chief-ray "slice magnification" to decide how
many fields to draw.

### 7.10 Lens library `data/lenses/` (`10_lens_library.py`)

```powershell
conda run -n lenssim python scripts/10_lens_library.py                 # export + validate all
conda run -n lenssim python scripts/11_conoscope.py --lens wide_angle_100fov   # conoscopic usage check
```

| Name | Surfaces | f (mm) | EPD (mm) | Field | ΔEFL vs optiland | per-ray max\|Δ\| |
|---|---|---|---|---|---|---|
| `wide_angle_100fov` | 19 | 0.6560 | 0.164 | ±50° | 0.049% | 0.084 µm |
| `wide_angle_170fov` | 17 | 0.2049 | 0.114 | ±85° | 0.051% | 0.038 µm |
| `petzval_f14` | 9 | 50.541 | 36.13 | ±7° | 0.085% | 0.37 µm |
| `double_gauss` | 11 | 99.982 | 20.00 | ±14° | 0.022% | 0.15 µm |
| `projection_120fov` | 24 | 1.1229 | 0.401 | ±60° | 0.041% | 0.022 µm |

* **Provenance**: the prescription values come from optiland 0.6.3's public `samples.objectives`
  examples (docstrings carry the upstream source, e.g. `ObjectiveUS008879901` is based on US patent
  8,879,901). This project **only performs format conversion, stop setting and validation**; it does
  not modify the optical parameters, nor claim rights over the prescriptions themselves; redistribution
  must also credit optiland.
* **Aperture convention**: the original prescriptions have **no mechanical apertures**, so library lenses
  never vignette (`semi_aperture=1e6`); only the **stop is back-solved from the reference EPD**
  (`0.5·EPD·|y_stop|`). This is directly related to "is the irradiance too high" (see §6.8).
* **About conoscopic lenses**: there is **no** public conoscopic prescription online (only the Zemax
  knowledge-base "conoscopic sensor" example, Thorlabs f-theta catalogue lenses, and patents). The
  practical approach is to use a wide-angle/fisheye prescription as a front-focal-plane conoscope;
  measurements in §6.10: `wide_angle_100fov` satisfies the sine condition to ±2% within 34°.
* **Known limitation**: `ffl()` (front focal length) is still unstable for f < 1 mm micro lenses (the
  front focus nearly touches the first vertex, so the paraxial root-finding degenerates) and returns
  `nan`; this does not affect field/irradiance/per-ray computation, only the "put the object at the
  front focal plane" usage — §6.10 therefore uses **collimated beams** to measure the same angle mapping
  (the two are equivalent).

### 7.11 Importing lenses from Zemax / CODE V (`lenssim.fileio`, `scripts/12_import_lens.py`)

`lens.prescription` no longer accepts only this repository's JSON: `.zmx` (Zemax sequential mode) and
`.seq` (CODE V) are dispatched by suffix to `src/lenssim/fileio/` and converted into the same
`LensSystem`, so every downstream tracing/irradiance/scene code path stays untouched. The parsers are
plain-numpy, **independent of optiland or the ZOS-API**.

```powershell
# import, print the surface table + paraxial data (--compare adds a per-surface diff against our JSON)
conda run -n lenssim python scripts/12_import_lens.py data/import/cooke_triplet.zmx --compare data/cooke_triplet_f50.json

# convert to this repository's JSON, then use it directly in configs/*.yaml
conda run -n lenssim python scripts/12_import_lens.py my_lens.zmx --out data/lenses/my_lens.json

# export back for a round-trip check in OpticStudio / CODE V
python -c "import sys; sys.path.insert(0,'src'); from lenssim import LensSystem; LensSystem.from_file('m.zmx').save('m.seq')"

# self-test: round trip / unit conversion / stop rules / unsupported surfaces / scene hookup
conda run -n lenssim python scripts/12_import_lens.py --selftest
```

In a scene file (the `import` block is optional):

```yaml
lens:
  prescription: ../data/import/cooke_triplet.zmx   # relative to the scene file or the repo root
  stop: {epd: 10}                                  # optional: override the stop aperture in the file
  import: {strict: false, glass_map: {SK16_OHARA: N-SK16}}
  focus: {mode: geometric_best, object_distance: 300}
```

**Supported keywords** (enough for a regular spherical system at "lens data editor" level):

| File | Parsed content |
|---|---|
| `.zmx` | `VERS/MODE/NAME/UNIT/ENPD/WAVM`, `SURF n`, `TYPE STANDARD`, `CURV`, `DISZ`, `GLAS` (incl. the `SCHOTT SK16` catalogue prefix), `DIAM/FLAP`, `STOP` (also on the `SURF` line), `COMM`, `!` comment lines |
| `.seq` | `LEN/DIM/WL/TITLE/EPD/REF`, `SO n`/`S n`, `RDY/RAD`, `CUY`, `THI`, `GLA`, `SDY/APY/AP`, `STO`, `S1..S7` ranges, "one column of values for consecutive surfaces" shorthand |

**Conversion rules** (they decide whether the imported numbers agree with the original file):

* **Surface 0 is the object surface**: only its `DISZ` (the `THI` after `SO 0 0` in `.seq`) becomes the
  object distance; the image plane is always the last surface.
* **Units are converted to mm**: `UNIT MM/CM/M/INCH`, `DIM MM/IN`; `WAVM`/`WL` become nm.
* **Stop**: a `STOP` flag in the file wins; otherwise the **smallest-aperture surface** is used; if only
  `ENPD/EPD` exists and the stop has no aperture, it is back-solved as `0.5·EPD·|y_stop|`. The rule used
  is recorded in `system.meta["import"]["stop_rule"]`.
* **Glass**: resolved through the `opticalglass` catalogues, `SK16`/`N-SK16` are interchangeable and
  `SCHOTT SK16` picks the resolvable token; unknown names must be mapped with `--glass-map SRC=DST`,
  otherwise the import fails (it never silently becomes air).
* **Unsupported ⇒ hard error**: aspheres (`CONI≠0`, `PARM`, `EVENASPH`, `ASP`), coordinate breaks /
  tilts / decentres (`TYPE COORDBRK`, `YDE/XDE/ADE`), cylindrical/toroidal surfaces, mirrors
  (`MIRROR`/`REFL`) and `MODE NONSEQ`. Add `--approximate` (`import: {strict: false}` in YAML) to
  approximate them instead; every approximation is listed in `system.meta["import"]["approximations"]`
  so a report can show which numbers are not "as-designed".
* `.len` is CODE V's **binary** lens file: the importer says so explicitly and asks for a `.seq` export.

The self-test (`results/import_selftest.md`) covers: JSON→`.zmx`→read back with per-surface
max|Δ| = 2.3e−10 mm and ΔEFL = 3.3e−11%; JSON→`.seq` 2.0e−12 mm and ΔEFL = 0; `SCHOTT SK16`, `STOP` on
the `SURF` line, ENPD-only apertures, `UNIT INCH` and `S1..S2` range assignment all round-trip
correctly; aspheres, coordinate breaks and binary `.len` files are detected and rejected.

---

## 8. Units and conventions

* Length in mm, wavelength in nm; the wavelength interface matches `opticalglass.calc_rindex` (nm).
* Photometric/radiometric quantities in SI: radiance L W/(m²·sr), intensity I W/sr, irradiance W/m².
  The source emitting area is converted to m² inside `sources.py` (geometry stays in mm), avoiding
  unit errors of order 10⁶.
* Coordinates: z is the optical axis, the first surface vertex is z = 0, the object plane is at z = −300;
  `Surface.thickness` is "distance to the next surface", so **the image distance is stored in the
  thickness of the last lens surface**.

---

## 9. Limitations and future work

1. **No coatings/absorption**: 100% transmission by default (a per-surface Fresnel/transmission factor
   can be multiplied in `tracer`).
2. **Mostly monochromatic**: multi-spectral capability exists (SPD + per-ray dispersion), but all
   irradiance numbers in the report are monochromatic at 550 nm.
3. **Diffraction PSF uses a paraxial mapping**: stop grid → exit pupil, planar reference wavefront;
   error < 1% at NA ≈ 0.08.
4. **Mechanical apertures are back-derived from "beam footprint + 0.5 mm"** (the prescription itself
   carries no mechanical drawing), so vignetting comes only from the stop and fields beyond 20°.
5. **Baffles/stray light**: by default an "opaque annular baffle around the lens" is assumed (direct
   light fully blocked); no baffle reflections or barrel-wall scattering are modelled; the
   without-baffle comparison is in §6.6.
6. **The image plane is treated as an ideal flat detector**: no pixel fill factor, microlenses, quantum
   efficiency or scattering stray light.
7. Forward Monte Carlo statistical noise is inversely proportional to the ray count: per-pixel noise =
   1/√N_bin; every curve in the report states its normalisation.
8. **External-model import only covers spherical/planar coaxial systems**: aspheres, tilts/decentres,
   cylindrical surfaces and mirrors raise a clear error (`--approximate` approximates them and records
   the fact in `meta`); CODE V support is text `.seq` only, binary `.len` must be exported first.

Future additions: real coating transmission, multi-spectral/white-light synthesis, joint MTF and
relative-illuminance assessment, non-rotationally-symmetric (decentred/tilted) surfaces, detector MTF
(pixel integration) and noise models. (Zemax `.zmx` / CODE V `.seq` import is already supported, see §7.11.)

---

## 10. Key parameters quick reference

| Parameter | Value |
|---|---|
| Object / image distance (in focus) | 300 mm / 51.690 mm |
| Magnification / object-side half field (135FF) | −0.1904 / 20.75° |
| EFL / F#(∞) / EPD | 50.0000 mm / 5.0000 / 10.0 mm |
| BFD / FFL / principal planes z_P1, z_P2 | 42.4151 / −37.3459 mm / 12.6541, 10.3841 mm |
| Entrance pupil (300 mm conjugate) | z = +11.51 mm, r = 5.00 mm |
| Exit pupil / z_ref | z = +9.22 mm, r = 5.117 mm / 60.14 mm |
| Image-side NA′ (paraxial / measured equivalent) | 0.0843 / 0.0831 |
| Airy first dark-ring radius | 3.98 µm |
| On-axis irradiance (L = 1) | 2.17e−2 W/m² (theory 2.23e−2) |
| Relative illuminance (full field) | 84.0% (cos⁴ = 73.0%, cos² = 85.4%) |