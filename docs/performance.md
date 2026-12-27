# Parallel Scaling and I/O

`av-wrf` launches `real.exe` and `wrf.exe` with `AV_WRF_MPI_RANKS` MPI ranks. Every
launched rank computes; history writes are synchronous. The default is four
ranks. WRF derives its own decomposition from the locked rank count, so no
runtime variable can change an already planned layout.

## Environment

| Variable | Default | Purpose |
| :--- | --- | --- |
| `AV_WRF_MPI_RANKS` | `4` | Total MPI ranks passed to the launcher and frozen in the RunLock. |
| `AV_WRF_MPI_LAUNCHER` | `mpirun -np` | Launcher and rank flag; the runner appends ranks and executable. |

For a Slurm allocation, override the launcher:

```sh
export AV_WRF_MPI_LAUNCHER='srun --mpi=pmix -n'
export AV_WRF_MPI_RANKS=4
```

The runner appends the rank count and the solver executable, so the command is
`... -n 4 /opt/av-wrf/bin/wrf.exe`.

## Decomposition

WRF's pinned default mesh is the largest divisor of the rank count no greater
than `sqrt(ranks)` in x and the remainder in y. `check` and `plan` use the same
helper to reject a rank count that would create a patch narrower than WRF's
ten-cell minimum on any resolved domain.

| Ranks | Mesh |
| ---: | ---: |
| 1 | 1x1 |
| 2 | 1x2 |
| 3 | 1x3 |
| 4 | 2x2 |
| 8 | 2x4 |
| 12 | 3x4 |
| 16 | 4x4 |

The RunLock records the rank count. Namelists omit `nproc_x`/`nproc_y` and set
`nio_tasks_per_group = 0`, so the pinned native implementation owns the layout.

## Qualification

Qualify two ranks with one OpenMP thread per rank on the target host first, then
compare four ranks. Admit higher counts only after measured memory and elapsed
time fit the operating policy. WPS stages currently run serially; measure any
future parallel WPS change separately. Scheduled products run 64 ranks on
64-vCPU Graviton hosts (`mpi_ranks` in
[forecasts.yaml](../config/operations/forecasts.yaml)).

## Measured production solves

18-27 December 2026, 64 ranks, 78 h integration (6 h spin-up + 72 h), from
each solve job's RunsOn cost line. Grids are solved mass cells, before the
publication trim.

| Grid | Solved cells | Solve job | Spot cost | Reruns |
| :--- | :--- | ---: | ---: | ---: |
| 3 km, ICON-EU | 222 x 192, one domain | 59-70 min | $1.22-1.58 | 0 of 10 |
| 1 km, RRFS | 174 x 132, one domain | 126-135 min | $2.75-3.23 | 1 of 10 |
| 1.5 km, ICON global | 285 x 222 + 4.5 km parent | 214-254 min | $4.53-5.71 | 2 of 10 |

Instance family moves a run by about 8% (`c9g` fastest). Size a new domain
from these rates before a native run:

- 3 km: ~1.5 min per 1,000 cells.
- 1.5 km with its 4.5 km parent: 3.4-4.0 min per 1,000 child cells.
- 1 km: 4.4-5.9 min per 1,000 cells. The low end is the 3 km rate x3 for the
  shorter step; the high end is the measured 1 km run. Radiation runs every
  3 min on every grid, so the x3 rule overstates it slightly.

A 48 h product (54 h integration) takes about 0.69x. Steep terrain can shrink
the adaptive step of every domain in the run; allow up to +20% and measure.

Spot hosts cost $1.22-1.47 an hour. A spot interruption reruns the job,
on-demand when spot is short, and the interrupted attempt is billed too. The
3 reruns cost $8.15-12.54 each, so a month ran 1.29x spot overall and 1.43x
for the long two-domain run. Moving from 24 to 64 ranks made the 3 km run
1.8-2.0x faster at the same or lower cost and the 1 km run 1.5-1.7x faster at
about 10-15% more; the 1.5 km figure is in [operations](operations.md).
