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

- **Dynamic workflow run names** (`.github/workflows/forecast.yml`,
  [#42](https://github.com/avlayers/av-wrf/issues/42)): set `run-name` from
  `product_id` and `cycle` so concurrent regional dispatches inside overlapping
  forcing windows stay unambiguous to `av-clock`.

## Next

- **Zarr partition retention** (`src/av_wrf/runner/publish.py`,
  [#43](https://github.com/avlayers/av-wrf/issues/43)): prune old
  `upstream/<model>/YYYYMMDD/HH/` Zarr partitions after a successful publish
  while retaining the newest cycles and the cycle pinned by `latest.json`.
- **Convective gust calibration study** (`src/av_wrf/core/thermo.py`,
  [#44](https://github.com/avlayers/av-wrf/issues/44)): run a 30-day station
  wind and gust residual study to calibrate `IFS_GUST_COEFF` against
  observations before changing published gusts.
- **Audit follow-ups** (`src/av_wrf`, `.github/workflows`,
  [#40](https://github.com/avlayers/av-wrf/issues/40)): owner-decision items
  from the Dec 13 audit covering peak gust, moisture repair flag, verification,
  and publish handoff (initialization run labels and image digest recording
  shipped in [#41](https://github.com/avlayers/av-wrf/pull/41)).

## Later

- **Deeper vertical export, land mask & twice-daily cadence** (`config/`,
  `vendor/producer-contract/`,
  [#38](https://github.com/avlayers/av-wrf/issues/38)): raise
  `exported_levels_k > 40` and evaluate twice-daily runs as the producer
  prerequisite for mountain-wave transects
  (`av-layers` [#337](https://github.com/avlayers/av-layers/issues/337)), and
  export `XLAND` for land/water donor partitioning
  (`av-layers` [#336](https://github.com/avlayers/av-layers/issues/336)).
  Fifty-five vertical levels, `50 hPa` top, upper Rayleigh damping, and
  adaptive stepping already run on `main`.
- **Convective inhibition export** (`src/av_wrf/codecs/wrf_nc.py`,
  `vendor/producer-contract/`,
  [#45](https://github.com/avlayers/av-wrf/issues/45)): design `AFWA_CIN_MU`
  export and a coordinated `wrf-zarr-v3` consumer contract update with
  `av-layers`.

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
