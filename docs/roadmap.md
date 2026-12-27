# Roadmap

Proposed work, grouped by priority from the shared
[issue convention](https://github.com/avlayers/av-layers/blob/main/docs/issues.md)
(`Now` holds `P0:launch-blocker` and `P1:pre-launch`, `Next` holds
`P2:post-launch`, `Later` holds `P3:later`). Each item names its owner area and
GitHub issue; issues hold plans and checklists, and merged pull requests hold
the history. Shipped behaviour lives in [architecture](architecture.md),
[science](science.md), [operations](operations.md) and
[reference](reference.md); the delivery phases and release gates live in
[plan](plan.md).

## Now

No open `P0` or `P1` items.

## Next

- **Audit follow-ups** (`src/av_wrf`, `.github/workflows`,
  [#40](https://github.com/avlayers/av-wrf/issues/40)): owner-decision items
  from the Dec 13 audit covering peak gust, moisture repair flag, verification,
  and publish handoff (initialization run labels and image digest recording
  shipped in [#41](https://github.com/avlayers/av-wrf/pull/41)).
- **Convective gust calibration study** (`src/av_wrf/core/thermo.py`,
  [#44](https://github.com/avlayers/av-wrf/issues/44)): run a 30-day station
  wind and gust residual study to calibrate `IFS_GUST_COEFF` against
  observations before changing published gusts.
- **Bot-token hand-off** (`.github/workflows`,
  [#65](https://github.com/avlayers/av-wrf/issues/65)): dispatch the
  `av-layers` hand-off with a bot token instead of a personal one.
- **GLO-30 terrain trial** (`config/`, `src/av_wrf/runner/geog.py`,
  [#66](https://github.com/avlayers/av-wrf/issues/66)): test Copernicus GLO-30
  against stock terrain on a fixed grid before any default change.

## Later

- **ICON-EU 3 km forcing and resolution** (`config/`,
  [#64](https://github.com/avlayers/av-wrf/issues/64)): on hold for an owner
  decision. Score the 3 km run against stations first. Then, separately,
  test GFS and IFS forcing shadows and price a finer grid: 1.5 km over the
  whole region or the flying core, or 1 km over the core or everywhere, from
  [measured solves](performance.md#measured-production-solves).
- **Deeper vertical export, land mask & twice-daily cadence** (`config/`,
  `vendor/producer-contract/`,
  [#38](https://github.com/avlayers/av-wrf/issues/38)): raise
  `exported_levels_k > 40`, evaluate twice-daily runs, and
  export `XLAND` for land/water donor partitioning
  (`av-layers` [#336](https://github.com/avlayers/av-layers/issues/336)).
  Fifty-five vertical levels, `50 hPa` top, upper Rayleigh damping, and
  adaptive stepping already run on `main`. Mountain-wave transects shipped
  on today's runs (`av-layers`
  [#337](https://github.com/avlayers/av-layers/issues/337)), so they no
  longer wait on this.

## Constraints

Every item holds these guardrails:

1. **Strict producer boundary.** `av-wrf` publishes native model-level Zarr v3
   frames and cycle receipts. Parcel thermodynamics, subgrid DEM columns,
   sample packs, and tiles belong exclusively to `av-layers`.
2. **Declarative configuration only.** Region, product, domain, source,
   science, and output profiles live exclusively under [`config/`](../config/README.md);
   keep region and product IDs out of code, workflows, and Markdown docs.
3. **Coordinated wire contract.** Any `wrf-zarr-v3` field or schema change
   syncs with `av-layers` via `scripts/sync_contract.py` and passes the
   independent oracle suite.
