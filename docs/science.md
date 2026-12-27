# Science, Mathematical Formulations, and Assumptions

`av-wrf` owns numerical weather integration (`WPS` + `WRF-ARW`) and deterministic
post-processing into [`wrf-zarr-v3`](../vendor/producer-contract/wrf-zarr-v3.schema.json).
Downstream `av-layers` (`@av/thermodynamics`, `@av/soaring`, `@av/forecast`)
owns dry-parcel ascent (`dry-lenschow-1p2-model-levels-v2`), Deardorff $w_*$,
Lenschow & Stephens (1980) updraft profiles, Copernicus GLO-90 subgrid terrain
columns, sample packs, and tiles. The producer/consumer conventions follow.

## 1. Physical Constants: WRF Inversion vs. Consumer Parcel Evaluation

`av-wrf` and `av-layers` deliberately use two distinct constant sets on
their respective sides of the Zarr v3 contract:

| Quantity | `av-wrf` (`core/thermo.py`, WRF internal) | `av-layers` (`@av/thermodynamics`) | Reason for Split |
| :--- | :--- | :--- | :--- |
| $T_0$ ($\text{K}$, pert. offset) | `300.0` (`t0` in [`module_model_constants.F`](https://github.com/wrf-model/WRF/blob/v4.8.0/share/module_model_constants.F)) | — | WRF `T = \theta - 300` is fixed at `300 K` regardless of namelist `base_temp` |
| $R_d$ ($\text{J kg}^{-1}\text{ K}^{-1}$) | `287.0` ([`module_model_constants.F`](https://github.com/wrf-model/WRF/blob/v4.8.0/share/module_model_constants.F)) | `287.05` (WMO) | Exact inversion of WRF `T` / `THM` without upper-air drift |
| $c_{pd}$ ($\text{J kg}^{-1}\text{ K}^{-1}$) | `1004.5` ($= \frac{7}{2} R_d$, $\kappa = \frac{2}{7}$ exact) | `1004.0` ($\kappa = 0.2859$, mixed-layer `0.2854`) | Matches WRF RK3 equation of state to machine precision |
| $R_v$ ($\text{J kg}^{-1}\text{ K}^{-1}$) | `461.6` ($R_v / R_d = 1.608362$, $\delta = 0.608362$) | $\epsilon = 0.622 \implies \delta = 0.607717$ | Matches WRF `THM = \theta(1 + (R_v/R_d)q_v) - 300` |
| $L_v$ ($\text{J kg}^{-1}$) | `2,500,000` (`xlv` in WRF) | `2,501,000` (Bolton 1980) | Used in `av-wrf` only for convective gust buoyancy |
| Gravity $g$ ($\text{m s}^{-2}$) | `9.81` (`g` in WRF) | `9.80665` (WMO $g_0$) | Preserves `(PH + PHB) / 9.81 == HGT` at ground ($k_w = 0$) |
| Earth radius $R_\oplus$ ($\text{m}$) | `6,370,000` (`reradius` in WPS/WRF) | `6,370,000` (passed via `LambertConformalGrid`) | Single-owner Lambert descriptor eliminates projection drift |

- **Why `(PH + PHB) / 9.81` must not use `9.80665`:** WRF initializes base-state
  geopotential at the surface face as $\text{PHB}(k_w = 0) = 9.81 \cdot \text{HGT}$.
  Dividing by `9.80665` over a `4,100 m` massif would introduce a `+1.40 m`
  ground-datum offset relative to `terrain_m` (`HGT`), distorting near-surface
  `heightM - terrainM` AGL differences in `av-layers`.
- **Vertical geoid datum (`EGM96` vs. `EGM2008`):** Stock WPS `topo_gmted2010_30s`
  (`dem_source: default`, [USGS OFR 2011-1073](https://pubs.usgs.gov/of/2011/1073/pdf/of2011-1073.pdf))
  uses `EGM96` with regional exceptions, whereas `Copernicus DEM DGED 2023_1 GLO-30`
  and `av-layers` (`Copernicus GLO-90`) use `EGM2008`. `ReadyReceipt.grid`
  records `demSource` and `landuseSource` explicitly; internal WRF AGL heights
  `(PH + PHB)/9.81 - HGT` remain datum-consistent within WRF, and switching
  `dem_source` to Copernicus `GLO-30` in Phase 5 unifies both sides on `EGM2008`.

## 2. Temperature, Moisture, and Consumer Saturation Guards

1. **Sensible air temperature (`T` vs. `THM`):** Even with moist potential
   temperature dynamics (`use_theta_m = 1`, [Skamarock et al. 2019](https://www2.mmm.ucar.edu/wrf/users/docs/technote/v4_technote.pdf)
   Eq. 2.11), `wrfout` `T` stores dry perturbation potential temperature
   $\theta - 300\text{ K}$ (`WRF_T0_K = 300.0`, distinct from namelist `base_temp`),
   while `THM` stores $\theta_m - 300\text{ K} = \theta(1 + (R_v/R_d)q_v) - 300\text{ K}$
   ([WRF Users' Guide Ch. 5](https://www2.mmm.ucar.edu/wrf/users/docs/user_guide_v4/v4.4/users_guide_chap5.html),
   [WRF Forum #5569](https://forum.mmm.ucar.edu/threads/accessing-variables-on-head_grid.5569/)).
   The NetCDF reader checks `T` and `THM` on exported levels and rejects masked
   or invalid values at the file boundary.
2. **Specific humidity & omission of `rhPercent`:** WRF `QVAPOR` and `Q2` are
   water-vapor mixing ratios $r$ (`kg/kg dry air`), converted via $q = r / (1 + r)$.
   Published `pressure_pa` is WRF's hydrostatic pressure `P_HYD`, the column that
   agrees with the hydrostatic `PSFC` published as `surface_pressure_pa`. Total
   thermodynamic pressure `P + PB` adds the nonhydrostatic part: in strong mountain
   flow it differed from `P_HYD` by up to 7 hPa near the ground and exceeded `PSFC`
   at the lowest level in hundreds of cells an hour. Temperature is derived from
   `P + PB`; omega and the cloud layers use the published column, so the omega
   inverse in §4 stays exact. Rebuilt from the published pair, potential temperature
   differs by at most about 0.7 K and dewpoint by about 0.15 K. WRF's moist equation
   of state includes vapor; the dry hydrostatic coordinate pressure in §3 is a
   separate quantity.
   [WRF output definitions](https://www2.mmm.ucar.edu/wrf/site/documentation/users_guide/output.html),
   [pinned equation of state](https://github.com/wrf-model/WRF/blob/06d4240ae989cc3e50af412bb472df3d9048783c/dyn_em/module_big_step_utilities_em.F#L1056-L1075).
   Model-level `rhPercent` is intentionally omitted because `av-layers`
   (`packages/forecast/src/native-fields.ts`) computes dewpoint directly from
   `spfhKgKg` and `pressurePa`, matching `ICON-EU` and `RRFS`.
3. **2 m Bolton liquid-saturation guard (`clamp_spfh_2m_vec`):** The selected
   MYNN surface layer (`sf_sfclay_physics = 5`) supplies native `Q2`.
   That diagnostic can undershoot zero; values down to `-0.01 kg/kg` are floored
   before conversion, and a lower value is rejected. `av-wrf` then caps
   `spfh_2m_kgkg` at consumer Bolton (1980) liquid saturation
   ($e_s = 6.112 \exp(17.67 T_c / (T_c + 243.5))\text{ hPa}$, $\epsilon = 0.622$)
   with $2^{-14}$ mantissa headroom so `keepbits = 15` rounding never exceeds `100%` RH.
4. **Initialization humidity:** `use_sh_qv` selects direct vertical interpolation
   of mixing ratio from specific-humidity inputs. Its false branch reconstructs
   mixing ratio from interpolated RH and temperature after pressure is available.
   GFS supplies RH; the IFS, ICON, and RRFS recipes supply specific humidity.
   The ICON global mesh publishes `TD_2M` and no `QV_2M`, so that recipe derives
   2 m specific humidity from dewpoint and surface pressure with the Magnus
   form WRF's own ICON path uses. It reads native levels 44 to 120 every
   forecast hour through f078: the half levels above about 21 km are flat, and
   full level 44 stays below 32 hPa, under the 50 hPa model top.
   [WRF interpolation](https://github.com/wrf-model/WRF/blob/06d4240ae989cc3e50af412bb472df3d9048783c/dyn_em/module_initialize_real.F#L1743-L1759),
   [final humidity conversion](https://github.com/wrf-model/WRF/blob/06d4240ae989cc3e50af412bb472df3d9048783c/dyn_em/module_initialize_real.F#L4113-L4144).

## 3. Vertical Coordinate, Mountain Compression, & Consumer `20 m` / `1,000 m` Gates

1. **WRF `SUBROUTINE levels` (`auto_levels_opt = 2`) & cubic hybrid coordinate (`core/vertical.py`):**
   Following [Skamarock et al. (2019, Eqs. 2.2–2.6 & 5.3–5.7)](https://www2.mmm.ucar.edu/wrf/users/docs/technote/v4_technote.pdf)
   and [`dyn_em/module_initialize_real.F`](https://github.com/wrf-model/WRF/blob/v4.8.0/dyn_em/module_initialize_real.F),
   `auto_levels_opt = 2` (`e_vert = 55`) stretches domain-wide $\eta \in [1, 0]$
   levels using isothermal `tt = 290 K`, clamped `(dzmax/2 - dz)/(dzmax/2)` blend
   from `dzstretch_s` to `dzstretch_u`, and constant-`dz` upper fill down to
   `p_top_pa = 5,000 Pa`. WRF limits that fill to `1.5 * max_dz`. `hybrid_opt = 2`
   (`etac = 0.2`) maps the faces over terrain using
   $$p_d(\eta) = B(\eta)(\bar{p}_s - p_t) + [\eta - B(\eta)] \, (p_0 - p_t) + p_t$$
   `av-wrf check` and `plan` verify `e_vert` reaches `p_top_pa` and $\Delta p_d > 0$
   across `terrain_elevations_m`. The reference column uses WRF's default 200 K
   isothermal floor. `solve` verifies `ZNW` and checks initialized column geometry
   immediately after `real.exe`. `post` and `publish` enforce column pressure order.
2. **Lowest mass midpoint vs. consumer `minimumLevelAglM = 20 m`:** `av-layers`
   (`NATIVE_DIAGNOSTIC_PARAMETERS.minimumLevelAglM = 20`) discards any model level
   at or below `20.0 m` AGL. Shipped domain profiles use `dzbot_m = 50.0` (placing
   level 0 at `~25.3 m` AGL in valleys and `~21.9 m` AGL even over `5,137 m` Mount
   Ararat), and both `vertical.py` and `post.py` reject `level[0] <= 20.0 m` AGL
   and count only usable levels in `(20, 2000]` m AGL toward `min_bl_levels_2km_agl`.
   On the archived pilot's 38 exported levels, reducing `dzstretch_s` from 1.11
   to 1.09 raised the minimum count from 17 to 19 and lowered the minimum column
   top from 6.43 km to 4.98 km AGL.
3. **Summer thermal-expansion headroom (`max_dz_m <= 900 m` vs. `1,000 m`):**
   `av-layers` (`packages/soaring/src/column.ts:159`) rejects an **entire
   column as `unavailable`** if any adjacent level gap exceeds `maximumProfileGapM = 1,000 m`.
   `vertical.py` enforces `max_dz_m <= 900 m` (`850 m` in shipped domain profiles),
   and `post.py` verifies actual exported `height_msl_m - terrain_m` gaps.

## 4. Winds, Vertical Velocity, MSLP, Surface Fluxes, and CAPE

1. **Grid-to-Earth wind rotation & solver vs. diagnostic CFL (`core/namelist.py`, `runner/solver_exec.py`):**
   WPS computes `SINALPHA` with an unsigned Lambert cone. Geography generation
   restores the southern sine sign on mass and staggered grids before hashing.
   Solve checks those signs before running WPS, and post normalizes imported WRF
   wind coefficients. [WPS `get_rotang`](https://github.com/wrf-model/WPS/blob/v4.7.0/geogrid/src/process_tile_module.F#L1873-L1895)
   Actual RK3 substep stability is gated on `namelist.py` (`\Delta t \le 6 \Delta x_{\text{phys}}`),
   solver logs, and `wrf.exe` completion. `DiagnosticsReceipt.max_cfl`
   uses grid-relative output winds and nominal cell spacing as a diagnostic proxy.
2. **Hydrostatic pressure-velocity proxy (`geometric_w_to_omega_vec`):** The producer
   encodes native WRF geometric $w$ as $-\rho_m g w$ using moist density and WRF
   constants. With specific humidity $q$ and $\delta = R_v/R_d - 1$, the inverse is
   $w = -\omega R_d T(1 + \delta q)/(pg)$, including nonhydrostatic motion within
   storage rounding. Material pressure velocity also depends on pressure evolution
   and advection. [Round-trip evidence](review-remediation.md#feedback-disposition-2026-11-13)
   checks the saved native velocity against the published fields.
   `av-layers` (`packages/soaring/src/convergence.ts`) reconstructs $q$ from
   dewpoint and pressure via Bolton (1980) for the moist inverse (within ~0.05%
   due to WMO vs. WRF constants), falling back to dry density ($q = 0$,
   underestimating $|w|$ by about 0.55% at `q = 0.01 kg/kg`) only when dewpoint
   is missing or yields an invalid mixing ratio.
3. **10 m gust and flux time support:** The endpoint gust estimate adapts the
   IFS turbulence term with native `PBLH` and a virtual-temperature flux from
   `HFX` and `LH`. It represents boundary-layer turbulence at the valid time.
   [IFS Cy43r1 §3.10.4, equations 3.97–3.99](https://doi.org/10.21957/sqvo5yxja)
   Exported sensible and latent fluxes use signed `ACHFX` and `ACLHF` differences.
   Precipitation uses bucket-adjusted `RAINC + RAINNC`. All three accumulators
   share the full interval between published valid times, so tail rain totals
   can be recovered by integrating the reported rate. A shorter heat window
   requires its own time support in the consumer contract.
4. **Plateau MSLP:** Positive native `AFWA_MSLP` values take precedence. Missing
   or nonpositive cells use the same sea-level pressure reduction and Shuell
   correction, reconstructed from the lowest mass level and surface pressure.
   [Native WRF AFWA MSLP](https://github.com/wrf-model/WRF/blob/06d4240ae989cc3e50af412bb472df3d9048783c/phys/module_diag_functions.F#L911-L962)
5. **CAPE & visibility provenance (`afwa_buoy_opt = 1`, `afwa_vis_opt = 1`):**
   Enabling `afwa_buoy_opt = 1` and `afwa_vis_opt = 1` in `&afwa`
   ([`registry.afwa`](https://github.com/wrf-model/WRF/blob/v4.8.0/Registry/registry.afwa))
   computes `AFWA_CAPE_MU` and `AFWA_VIS` (`m`). All three AFWA options
   (`afwa_diag_opt`, `afwa_buoy_opt`, `afwa_vis_opt`) are per-domain Registry
   arrays; compilation emits every active value explicitly. The pinned solver
   also normalizes an enabled option across all domains during consistency
   checks.
   [WRF AFWA normalization](https://github.com/wrf-model/WRF/blob/06d4240ae989cc3e50af412bb472df3d9048783c/share/module_check_a_mundo.F#L120-L189).
   WRF initializes the CAPE parcel at the lowest model level
   and searches for maximum equivalent potential temperature at pressures above
   the absolute `500 hPa` cutoff. [WRF `Buoyancy`](https://github.com/wrf-model/WRF/blob/06d4240ae989cc3e50af412bb472df3d9048783c/phys/module_diag_functions.F#L556-L603)
   `AFWA_VIS` (clear-air sentinel `999999 m`) is validated finite/non-negative
   and clamped to `[0, 60_000] m` (`visibility_m`, `keepbits=15`).
   The Zarr group and producer contract record these fields.

## 5. Comparison Against Dr. Jack Glendening (RASP / BLIPMAP) & Operational Caveats

- **Surface parcel excess (`T2` vs. RASP fixed $\Delta T$):** The selected MYNN
  surface layer (`sf_sfclay_physics = 5`) diagnoses `T2`.
  `av-layers` owns the parcel choice `parcelSurfaceDeltaTC = 0 K`;
  its suitability requires observation scoring.
- **Topographic radiation (`slope_rad = 1`, `topo_shading = 1`) vs. RASP `sfcsun`:**
  3 km slope aspect and `25 km` cast shadows enter Noah-MP's surface energy budget
  directly (`radt = 3 min`) without consumer double-counting.
  The [Noah-MP patch](../docker/patches/README.md) retains valid WRF albedo
  across steps with no incident shortwave so RRTMG receives a reflectance at dawn.
  Live post requires `SWDNB`, `SWUPB`, and `ALBEDO` at saved RRTMG times and
  checks same-plane flux bounds and illuminated albedo. Sparse archive reads may omit them.
- **Cold-start land state, snow, & high-altitude inland lakes:** Phase 1
  initializes Noah-MP soil layers from the selected forcing and integrates
  through the configured spin-up. Warm land-state cycling needs observation
  qualification.

## 6. Second-Pass Physics & Wire Decisions (2026-11)

- **MYNN-EDMF default:** WRF v4.8 couples subgrid cloud to radiation with
  `icloud = 1` and `icloud_bl = 1`. `CLDFRA_BL` contains the current total cloud
  fraction; coupled radiation copies it into `CLDFRA` at radiation calls.
  Live post requires and uses `CLDFRA_BL` with MYNN and `icloud_bl > 0`, so
  dissipated cloud clears between calls. Other schemes, disabled coupling and
  sparse archives without `CLDFRA_BL` use `CLDFRA`.
  [WRF radiation driver](https://github.com/wrf-model/WRF/blob/v4.8.0/phys/module_radiation_driver.F#L1403-L1416)
- **Lake physics:** The CLM lake model uses `LAKE_DEPTH` through `geo_em` and
  `met_em`. `sf_lake_physics`, `use_lakedepth`, `lakedepth_default`, and
  `lake_min_elev` carry one value per active domain. Explicit lake categories
  bypass WRF's elevation cutoff. Configured `ocean_seeds_lat_lon_deg` identify
  four-connected water bodies that use external water temperatures: geography
  sealing transfers their lake fractions and category to `ISWATER`, preserving
  terrain, water coverage and other lakes. Solve rejects uncorrected geography.
  [NCAR's MODIS sea classification guidance](https://forum.mmm.ucar.edu/threads/how-to-change-land-use-category-for-black-sea.10277/)
  The configured geography resolution selects the LAI and VAR_SSO tables.
- **Steep-eta 6th-order filtering (`diff_6th_slopeopt = 1`,
  `diff_6th_thresh = 0.10`):** Suppresses cross-inversion mixing along tilted
  eta surfaces over Ararat/Aragats while retaining the 6th-order filter on
  flat terrain.
- **Adaptive RK3 stepping (`use_adaptive_time_step = .true.`,
  `target_cfl = 1.2`, `target_hcfl = 0.84`):** WRF exempts adaptive steps from
  its `6 s/km` check and sets acoustic substeps from each step;
  [`physics_namelist`](../src/av_wrf/core/physics_namelist.py) owns admission
  bounds. Registry `max_domains` arrays (`target_cfl`, `target_hcfl`,
  `min/max_time_step`, `starting_time_step`, `max_step_increase_pct`) carry one
  value per domain; `use_adaptive_time_step`, `step_to_output_time`, and
  `adaptation_domain` stay scalar. `ICLOUD` and `ICLOUD_BL` are also scalar.
  Shin-Hong mixing and gravity-wave drag options carry one value per domain.
- **Concentric 1-way nest:** GFS `0.25°` and IFS `0.1°` exceed `3.5 x` the
  `3 km` child spacing, so `parent_grid_ratio = 3` builds a `9 km` d01 buffer
  with symmetric `parent_halo_cells`; ICON-EU `0.0625°` runs single-domain on
  the same published child coordinates. ICON global `0.125°` exceeds `3.5 x`
  a `1.5 km` child, so that pairing builds a `4.5 km` d01. d01 retains a positive history clock
  for adaptive alignment and delays history writes past the run. WPS generates
  only the initial child input.
- **Output diagnostics:** `initial_dps_dt_hpa_hr` measures the first six
  published intervals after spin-up. The sampled Courant proxy uses saved
  `DT`, staggered face thickness and center Lambert scale. WRF solver logs
  report integration stability.

### Nesting limitations

The producer runs one-way nests: the child receives the parent state and the
parent never receives the child. Lateral-boundary influence is expected inside
the relaxation zone and is not a model error. The full `3 km` domain keeps a
`30`-cell parent halo for GFS and IFS; pilot and matched `1 km` comparison
nests use `33` cells.
Those are deliberate per-product baselines, not a universal constant. Nested
skill still requires observation scoring.

### Forcing vertical resolution

ECMWF IFS Open Data supplies roughly `14` pressure levels, emitted as
`metgrid_levels = 15`. That column is coarse for a `55`-level hybrid
initialization. This is inventory information, not a qualified vertical
solution; GFS and ICON-EU are preferred when vertical structure matters.
The CONUS RRFS GRIB2 recipe supplies 45 isobaric levels and specific humidity
from the `prslev` and `2dfld` products. It leaves RRFS hybrid-level output on
its own route. A 55-level WRF column does not restore structure those isobars
omit, and the six-hour spin-up remains an experimental baseline.

### Gray-zone and steep-terrain caveats

`cu_physics = 0` at `3 km` is a convection-permitting experiment: the grid
resolves some deep convection and parameterizes none. The `3 km` suite also
uses the `hybrid_opt = 2`, `etac = 0.2` baseline. The GFS and IFS `9 km`
parent runs without cumulus and remains an unqualified experiment. Do not raise
ETAC or enable a cumulus scheme to silence a warning. Verification against
soarable-day observations remains required before claiming skill.

The boundary layer has a gray zone of its own. A summer convective layer
`3`-`4 km` deep is comparable to the `1`-`3 km` grids here, so the grid begins
to resolve the largest thermals and rolls while MYNN-EDMF still parameterizes
them. WRF then produces cells and rolls that are too large, too regular and
tied to the grid
([Ching et al. 2014](https://www2.mmm.ucar.edu/people/rotunno/Papers/Ching+2014_MWR.pdf)).
MYNN-EDMF's scale-aware settings did worse at `600 m`
([Angevine et al. 2020](https://repository.library.noaa.gov/view/noaa/29421)).
Finer grids add terrain-locked flow (slope, valley and ridge winds) but not
forecastable thermal positions, and they reproduce the forcing's synoptic,
soil-moisture and land-use errors more sharply. Point scores gain little from
finer spacing ([Golzio et al. 2021](https://doi.org/10.1007/s10546-021-00617-1)).

### Geography

Model terrain is stock geogrid output with its single `smth-desmth_special` pass on
every domain. Extra smoothing and a local slope limit were tried at 1.5 km to cure
lowest-level pressures above `PSFC`. The cause was the pressure definition in §2,
and stock terrain ran a full forecast without a CFL failure.

Stock `30` arc-second GMTED2010 terrain remains in use. Copernicus GLO-30 is
planned; this pass does not change the DEM.

## 7. Forecast comparisons at briefing time

**22 December 2026 · AV WRF `34d83c1` · AV Layers `9f7d740a`**

AV WRF can supply a reproducible regional forecast for a particular site
and deadline. Its value depends on whether the regional run gets the
incoming wind, stability and timing closer to observations than the best
alternative available then. A finer local solver can give a detailed
answer for the wrong wind direction.

### Where this producer fits

The [schedule](../config/operations/forecasts.yaml) selects three runs.
At this revision those [three scheduled products](reference.md#configured-products)
use 1–3 km grids, ICON, ICON-EU or RRFS forcing, six hours of spin-up and
72 hourly leads. The [science profiles](../config/profiles/science/)
use MYNN-EDMF boundary-layer mixing, Noah-MP land physics, slope radiation
and terrain shadows. These affect the timing of valley flow. Wind over a
specific obstacle remains below the grid scale.

| Comparison | Implication for this producer |
|---|---|
| [Aeris JOULES](https://democrats-science.house.gov/imo/media/doc/Kevin%20Petty%20Testimony.pdf#page=2) can take larger-scale forecast fields as input to a local large-eddy simulation (LES). | AV WRF could supply the evolving background atmosphere in such a comparison. A model-level store alone supplies neither the turbulent inflow nor an evaluated local solution. |
| [Whiffle Wind](https://docs.whiffle.cloud/under-the-hood) nests a 100 m LES inside a 2 km parent for wind resource assessment. Its [170-site study with RWE](https://doi.org/10.1088/1742-6596/3224/2/022040) separates the regional gain from the LES increment using historical forcing. | AV WRF corresponds most closely to the parent. Credit the regional step separately, then hold the parent fixed to isolate any local gain. Historical forcing gives a different test from day-ahead forecasting. |
| [Shearwater](https://www.shearwater.ai/software) combines weather with aircraft performance and planning. | The forecast consumer needs a particular version by a deadline. Keep aircraft response, local terrain corrections and interpretation downstream. |

### A published lead of +24 h can mean 21 h of usable lead

Illustrative UTC times for the same valid hour, tomorrow at 12:00.

| Event today | Time | Hours to valid time |
|---|---:|---:|
| Forcing cycle | 06:00 | 30 |
| Published forecast origin after spin-up | 12:00 | 24 |
| Crew fixes the briefing | 14:00 | 22 |
| First confirmed activation in AV Layers | 15:00 | 21 |

When supplied, the 06:00 forcing cycle labels the run in AV Layers.
The published +24 h lead counts from the producer's 12:00 origin.
At 14:00 this run is ineligible. An older build qualifies only if still
active and confirmed at 14:00. Preserve any gap or unconfirmed activation
as [the ledger records it](https://github.com/avlayers/av-layers/blob/9f7d740a/apps/archive/src/ledger.ts#L321-L340).
At 15:00 the new run can serve a 21-hour comparison. It still misses a
requirement for 24 hours of confirmed lead. Keep the missed deadline in
the availability count even if another model covers the hour.

[AV Clock](operations.md) dispatches work.
[Schedule math](../src/av_wrf/core/schedule.py) defines model times.
The [producer receipt](../src/av_wrf/contracts/receipts.py#L206-L229) identifies
completed output. The [consumer archive](https://github.com/avlayers/av-layers/blob/9f7d740a/apps/archive/src/matchup.ts#L194-L202)
checks which active build was confirmed by the decision time. What a
crew actually received, especially offline, needs separate evidence.

**Replay has a deadline too.** [Retention](operations.md#retention) can
prune upstream cycles older than seven days. A sampled map grid cannot
reconstruct the native 3D wind column. Before comparing methods, verify
that the archive can recover the permitted corridor, surrounding terrain,
levels, masks, build identity and source digest.

### Match the physical quantity before comparing errors

| Quantity | What must line up |
|---|---|
| Horizontal wind | [Post-processing](../src/av_wrf/core/post_3d.py) destaggers and rotates winds to east and north. Keep that frame through interpolation. Compare vectors at a common height, exposure and averaging interval. A valley meter can miss the wind entering a ridge. |
| Height | Section 1 documents stock GMTED2010 terrain, generally EGM96 with regional exceptions. WRF above-ground heights use its own surface. For local terrain in EGM2008, verify the source datum and convert absolute heights to that same orthometric reference before differencing. Retain the difference between model and surveyed terrain. |
| Vertical motion | Section 4 defines `omega_pas` as the moist-density encoding −ρgw. Recover geometric vertical velocity with the matching inverse. An updraft has negative omega. Match the instrument's sampling volume. Net glider climb also depends on aircraft sink and the consumer's terrain rules. |
| Gust | The 10 m estimate represents turbulence at the endpoint. An observed maximum over the preceding hour answers another question. Use the archive's gust comparability flag. |

**What would change the investment decision?** Compare a timely public
forecast, a simple calibrated wind forecast and the regional run on shared
site-hours, keeping late and missing cases visible. A local correction
must then earn its cost against the same parent and the existing
[Ridge rules](https://github.com/avlayers/av-layers/blob/9f7d740a/docs/research/ridge-lift.md).
Separate costs per timely forecast from the solver's runtime. If the
cheaper source ties for the required variable and deadline, use it for
that question. No head-to-head result or contract change follows here.

## 8. What a nested LES would require

**22 December 2026 · Feasibility review of the producer at `34d83c1`.**
Keep the regional forecast independently publishable. If observations
eventually justify a local large-eddy simulation (LES), the cleanest
comparison would drive a separate, short child run with a frozen regional
history. Preserve the parent's original delivery deadline and charge the
child for its own delay. [The nesting plan](plan.md#5-configurable-nesting-implementation-plan)
still defers this work.

### What Whiffle built

A regional model supplies evolving wind, stability and moisture. A finer
model evolves its own turbulent flow and surface exchange within those
conditions. One-way coupling means the local state cannot feed back into
the larger model. It says little about how turbulent inflow is generated.

- [Whiffle Wind](https://docs.whiffle.cloud/under-the-hood) describes a
  historical resource calculation with ERA5, a 256 km square parent at
  2 km and an open-boundary 100 m LES. Its vertical spacing starts at
  25 m. The daily GPU jobs allow six hours of regional spin-up and one
  hour of LES spin-up. The [site product](https://whiffle.nl/solutions/whiffle-wind-atlas/)
  offers refinement to 40 m. The [forecast service](https://whiffle.nl/solutions/whiffle-forecast/)
  has a separate delivery chain. The transferability of those settings
  to an issued mountain forecast is unknown.
- In the [ASPIRE study at Cabauw, §§3–5](https://doi.org/10.1002/qj.70147),
  the two scales share a model framework with different turbulence
  treatments. Periodic fine simulations run alongside the main domain.
  They supply fluctuations consistent with the regional flow at the
  inflow boundaries. Around hourly timescales the parent extent and
  mixing mattered more for 80 m horizontal wind variability than
  enlarging the LES domain at fixed spacing. A fine run can inherit
  missing variability or double-count it.
- [LAPSE-RATE, §§2–3](https://essd.copernicus.org/articles/13/697/2021/)
  gives a closer WRF precedent. A 1 km MYNN parent drove a 12-hour,
  111 m child directly at 9:1. This avoided an intermediate grid on
  which turbulence would be partly resolved and partly parameterized.
  The team ran twice daily on a supercomputer. In one canyon the
  HRRR-driven run was about 45 minutes late on the morning wind reversal.

### Trace the 1 km producer

The [configured products](reference.md#configured-products) and
[schedule](../config/operations/forecasts.yaml) identify the 1 km run.
Its RRFS source counts as approximately 3,006 m in the
[nesting check](../src/av_wrf/core/nesting.py). That falls below the
3.5 × 1,000 m trigger, so the regional run has **one** WRF domain.
The current helper can add a concentric, coarser buffer around a target.
A fine child covering just one valley is a different geometry.

| Boundary | What would have to change |
|---|---|
| Geometry and clock | The [parser](../src/av_wrf/contracts/config_parsers.py) accepts ratios 1, 2 or 3 and integer seconds. At 100 m, [step admission](../src/av_wrf/core/physics_namelist.py) allows about 0.6 s initially and at most 0.8 s adaptively. No positive integer step fits. Support fractional steps or validated subcycling, child placement and a shorter integration window. An intermediate 333 m grid would need its own mixing justification. |
| Turbulence and surface | [Physics compilation](../src/av_wrf/core/physics_namelist.py) repeats a single profile. A conventional [WRF LES](https://www2.mmm.ucar.edu/wrf/users/wrf_users_guide/build/html/physics.html) would retain regional boundary-layer physics outside and use three-dimensional subgrid mixing inside. Verify heat and moisture exchange, radiation, soil state, forest drag, turbulence at inflow and the distance needed for it to develop. Grid spacing alone cannot establish resolved turbulence, especially in stable air. |
| Height and terrain | Check bare earth, canopy height, slope filtering, datum and the cross-section of the actual pass. A 25 m first layer over level terrain would put its midpoint near 12.5 m. [Current admission](../src/av_wrf/core/vertical.py) requires the first published midpoint above 20 m. Preserve low levels for research separately. [Steep slopes](https://gmd.copernicus.org/articles/19/5139/2026/) can introduce spurious vertical motion and instability. |
| Forcing and output | [Namelists](../src/av_wrf/core/namelist.py) start domains together and suppress the outer domain's history in nested mode. The [published fields](reference.md) are trimmed and post-processed. The 1 km product exports 40 levels hourly. Neither a point archive nor this Zarr store carries the complete staggered native state for the two offline paths below. Retain the solver-specific inputs, boundary times and terrain with provenance. |

### Which implementation could answer the question?

| Route | Strongest case | Cost or confounder |
|---|---|---|
| **Separate WRF child** via [NCAR ndown](https://www2.mmm.ucar.edu/wrf/wrf_tutorial/ndown.html) | Best first reference if suitable parent history survives. Reuse native parent output plus fine-grid initialization to construct child initial and boundary files. Multiple comparisons can use the identical parent. | [The solver image](../docker/package-solver.sh) omits `ndown.exe`. The [solver cache](operations.md) has no documented retention guarantee. Check the actual variables, cadence, spin-up and interpolation. A late-starting child can miss the earlier surface evolution. |
| **Concurrent WRF nest** | Exchange evolving boundary conditions inside WRF. Avoid replay from sparse files. | In [adaptive mode](../src/av_wrf/core/physics_namelist.py#L204-L224) the inner domain governs stepping. Even with state feedback off, [the clock can change](https://github.com/wrf-model/WRF/blob/v4.8.0/dyn_em/adapt_timestep_em.F#L338-L349). Compare parent fields on matched clocks. Slow or failed children can delay the whole solve. |
| **Separate GPU LES** | [NCAR FastEddy](https://github.com/NCAR/FastEddy-model) has a [worked WRF coupling example](https://fasteddy-model.readthedocs.io/en/develop/Tutorials/cases_real/WRF_coupling_case0.html#genicbcs). Assess this route if repeated local runs have demonstrated value and CPU throughput limits delivery. | Its example takes a five-minute auxiliary stream including staggered winds, geopotential, thermodynamics and surface state. That cadence is an example. Verify interpolation, coupled physics, spin-up, GPU cost and failure isolation. [Whiffle also licenses its solver](https://whiffle.nl/solutions/whiffle-license/). Price, AV input compatibility and output rights need confirmation. |

### What fits before the briefing?

Four completed [64-rank solve jobs](../.github/workflows/forecast.yml#L333-L395)
at the reviewed revision report 35,103 steps each on one domain.
The [wall timer](../scripts/forecast_run.sh#L198-L215) covers input
verification and the container solve. It excludes preparation, publishing
and adoption. The cache hits were on prepared inputs.

| December 2026, 12 UTC origin | 18 | 19 | 20 | 21 |
|---|---:|---:|---:|---:|
| Measured seconds | [7,032](https://github.com/avlayers/av-wrf/actions/runs/50260444026/job/155052042611) | [6,789](https://github.com/avlayers/av-wrf/actions/runs/50466936197/job/155737004316) | [7,075](https://github.com/avlayers/av-wrf/actions/runs/50603552820/job/156170514844) | [6,725](https://github.com/avlayers/av-wrf/actions/runs/50763865459/job/156685279830) |

The untrimmed parent took 174 × 132 × 35,103 ≈ **806 million horizontal
cell updates** in 78 simulated hours. For comparison, assume a 0.5 s
child step, one hour of spin-up and six hours of interest. Divide the
child's horizontal cell count times 50,400 steps by that observed parent
count. These are illustrations of work added to the parent.

| Child footprint | Spacing | Horizontal cell updates | Relative to entire parent |
|---|---:|---:|---:|
| 20 km square | 1,000 / 9 m | 1.63 billion | 2.03× |
| 20 km square | 100 m | 2.02 billion | 2.50× |
| 40 km square | 100 m | 8.06 billion | 10.00× |

The assumed 0.5 s step is illustrative and has no stability result here.
These footprints include boundaries. The usable interior depends on
upwind fetch and the development of turbulence. The ratios omit vertical
layers, precursor domains, physics per step, communication, output and
hardware speed. They cannot predict runtime or price. For a six-hour
window plus spin-up delivered 30 minutes after all inputs are ready, the
child would need at least **14 simulated hours per wall hour** including
overhead. That is a hypothetical budget. Compare cost per on-time answer
including retries and gaps. Keep the regional fallback independently
timed and make its identity visible.
