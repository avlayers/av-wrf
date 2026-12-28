# Declarative Configuration (`config/`)

Sole owner of regional products, domains, and profiles bound into immutable
`RunLock` records during `av-wrf plan`.

```sh
uv run av-wrf check
```

- `products/*.yaml`: binds one domain, science, primary/candidate forcing, and
  output profile with explicit schedule and remaining-horizon policy (all active
  products are auto-listed in [`docs/reference.md`](../docs/reference.md)).
- `profiles/domains/*.yaml`: computational and published spherical Lambert
  geometry, vertical stretching, `terrain_elevations_m` checkpoints, and
  `geog_data_path` (mount WPS static geography at `/opt/av-wrf/geog`).
- [Land-use corrections](landuse/README.md) are pinned by the domain and applied before geogrid.
- `profiles/science/*.yaml`: frozen WRF v4.8 physics and dynamics parameters.
- `profiles/sources/*.yaml`: WPS boundary cadence (`interval_seconds`), target
  grid spacing after any remapping, WPS table, metgrid level counts, mirrors,
  and dissemination lag. GFS, ICON-EU, ICON global, IFS, and CONUS RRFS have acquisition recipes.
  New profiles use `metgrid_levels` and `metgrid_soil_levels` for prep.
  Existing bundles retain `pressure_level_count` and `soil_layer_centers_cm`
  to preserve their RunLock config hashes.
  Solve uses dimensions observed in `met_em`. Set `use_sh_qv` for inputs that
  preserve specific humidity through WPS into `real.exe`.
  A candidate records a comparison source. `check` reports its recipe
  availability. The scheduled run uses the primary source.
- `profiles/outputs/*.yaml`: lead hours, interval transitions, and the fixed
  Zarr v3 shard settings required by the wire schema.
- [`operations/forecasts.yaml`](operations/forecasts.yaml): forecast allowlist.
  Each run owns its `schedule_cron_utc`, `scheduled` and `notify` flags, solver
  `spot` flag, consumer repository, model, and environment. `scheduled: false`
  stays on the manual menu. `notify: false` publishes without the consumer
  event. av-clock dispatches every `scheduled: true` run; the workflow has no
  GitHub cron.

Unknown keys, templating syntax, and environment interpolation are rejected at
parse time, and `scripts/check_repo.py` rejects any
region or product identifier hardcoded outside `config/`. Run
`uv run python scripts/generate_reference.py` after editing any profile.

[Comparisons](comparisons/README.md) owns paired products, probes and consumer handoff.
