"""Post checks for accumulated fields, usable vertical levels and fixed WRF thermodynamics."""

from __future__ import annotations

import dataclasses
import sys
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
for p in (ROOT, ROOT / "src"):
    if str(p) not in sys.path:
        sys.path.insert(0, str(p))

from av_wrf.contracts import (  # noqa: E402
    WRF_ZARR_V3_FIELD_NAMES,
    CompBucket2D,
    CompMass2D,
    CompMass3D,
    CompStagX3D,
    CompStagY3D,
    CompStagZ3D,
    Slab2DF32,
    Slab2DI32,
    Slab3DF32,
)
from av_wrf.core import (  # noqa: E402
    KAPPA_DRY,
    P0_PA,
    RawWrfStepInput,
    build_accum_baseline,
    post_frame,
    validate_frame_columns,
)
from av_wrf.runner import load_bundle  # noqa: E402


def _synthetic_step(
    unix_s: int,
    iso_utc: str,
    ny: int,
    nx: int,
    nz: int,
    *,
    achfx: float,
    rainnc: float,
    i_rainnc: int,
    dz_face_m: float = 150.0,
) -> RawWrfStepInput:
    n2 = ny * nx

    def c2(val: float) -> CompMass2D:
        return CompMass2D(Slab2DF32.from_values(ny, nx, [val] * n2))

    def ci(val: int) -> CompBucket2D:
        return CompBucket2D(Slab2DI32.from_values(ny, nx, [val] * n2))

    def c3(val: float) -> CompMass3D:
        return CompMass3D(Slab3DF32.from_values(nz, ny, nx, [val] * (nz * n2)))

    pb_vals = [85_000.0 * (0.95**k) for k in range(nz) for _ in range(n2)]
    ph_vals = [0.0] * ((nz + 1) * n2)
    phb_vals = [(1200.0 + dz_face_m * k) * 9.81 for k in range(nz + 1) for _ in range(n2)]
    w_vals = [0.2 * (k + 1) for k in range(nz + 1) for _ in range(n2)]
    u_buf = [8.0] * (nz * ny * (nx + 1))
    v_buf = [2.0] * (nz * (ny + 1) * nx)
    return RawWrfStepInput(
        valid_time_utc=iso_utc,
        valid_time_unix_s=unix_s,
        terrain_m=c2(1200.0),
        cos_alpha=c2(1.0),
        sin_alpha=c2(0.0),
        psfc_pa=c2(88_000.0),
        t2_k=c2(292.0),
        q2_kgkg=c2(0.008),
        u10_grid_mps=c2(4.0),
        v10_grid_mps=c2(-3.0),
        hfx_wm2=c2(240.0),
        lh_wm2=c2(80.0),
        ustar_mps=c2(0.45),
        pblh_m=c2(1800.0),
        afwa_cape_jkg=c2(420.0),
        afwa_vis_m=c2(999_999.0),
        achfx_j_m2=c2(achfx),
        aclhf_j_m2=c2(achfx * 0.5),
        rainc_mm=c2(0.0),
        i_rainc=ci(0),
        rainnc_mm=c2(rainnc),
        i_rainnc=ci(i_rainnc),
        p_pert_pa=c3(0.0),
        pb_pa=CompMass3D(Slab3DF32.from_values(nz, ny, nx, pb_vals)),
        ph_stag_m2s2=CompStagZ3D(Slab3DF32.from_values(nz + 1, ny, nx, ph_vals)),
        phb_stag_m2s2=CompStagZ3D(Slab3DF32.from_values(nz + 1, ny, nx, phb_vals)),
        theta_pert_k=c3(12.0),
        qvapor_kgkg=c3(0.006),
        cldfra=c3(0.2),
        u_stag_mps=CompStagX3D(Slab3DF32.from_values(nz, ny, nx + 1, u_buf)),
        v_stag_mps=CompStagY3D(Slab3DF32.from_values(nz, ny + 1, nx, v_buf)),
        w_stag_mps=CompStagZ3D(Slab3DF32.from_values(nz + 1, ny, nx, w_vals)),
        p_hyd_pa=CompMass3D(Slab3DF32.from_values(nz, ny, nx, pb_vals)),
        dt_s=15,
    )


class TestPostFrame(unittest.TestCase):
    def test_post_frame_tail_flux_fixed_300k_pressure_order_and_nan_guards(self) -> None:
        prod_id = sorted((ROOT / "config" / "products").glob("*.yaml"))[0].stem
        bundle = load_bundle(ROOT / "config", prod_id)
        dom = dataclasses.replace(
            bundle.domain,
            e_we=6,
            e_sn=5,
            bdy_trim_cells=1,
            e_vert=5,
            exported_levels_k=3,
            min_bl_levels_2km_agl=3,
        )
        sci = dataclasses.replace(bundle.science, base_temp_k=290.0)
        f000 = _synthetic_step(
            1_000_000, "2026-11-12T00:00:00Z", 4, 5, 4, achfx=1.0e7, rainnc=98.0, i_rainnc=0
        )
        base0 = build_accum_baseline(f000, trim=1)

        f001 = _synthetic_step(
            1_003_600, "2026-11-12T01:00:00Z", 4, 5, 4, achfx=1.072e7, rainnc=1.6, i_rainnc=1
        )
        out1, base1 = post_frame(base0, f001, dom, sci)
        self.assertEqual(set(out1.fields_2d) | set(out1.fields_3d), set(WRF_ZARR_V3_FIELD_NAMES))
        self.assertGreater(validate_frame_columns(out1, dom), 0.0)
        self.assertAlmostEqual(out1.fields_2d["sensible_heat_flux_wm2"].at(0, 0), 200.0, delta=0.5)
        self.assertAlmostEqual(out1.fields_2d["precip_mm_hr"].at(0, 0), 3.6, places=2)
        self.assertAlmostEqual(out1.fields_2d["visibility_m"].at(0, 0), 60_000.0, places=0)
        for vis_val in (0.0, 250.0):
            f_vis = dataclasses.replace(
                f001,
                afwa_vis_m=CompMass2D(Slab2DF32.from_values(4, 5, [vis_val] * 20)),
            )
            out_vis, _ = post_frame(base0, f_vis, dom, sci)
            self.assertAlmostEqual(out_vis.fields_2d["visibility_m"].at(0, 0), vis_val, delta=0.05)
        for bad_vis in (float("nan"), float("inf")):
            f_bad = dataclasses.replace(
                f001,
                afwa_vis_m=CompMass2D(Slab2DF32.from_values(4, 5, [bad_vis] * 20)),
            )
            with self.assertRaisesRegex(ValueError, "Non-finite.*AFWA_VIS"):
                post_frame(base0, f_bad, dom, sci)
        expected_tk0 = (12.0 + 300.0) * ((85_000.0 / P0_PA) ** KAPPA_DRY)
        self.assertAlmostEqual(out1.fields_3d["temp_k"].at(0, 0, 0), expected_tk0, delta=0.02)

        f004 = _synthetic_step(
            1_014_400,
            "2026-11-12T04:00:00Z",
            4,
            5,
            4,
            achfx=9.64e6,
            rainnc=4.5,
            i_rainnc=1,
        )
        out4, _ = post_frame(base1, f004, dom, sci)
        self.assertEqual(out4.window_start_unix_s, 1_003_600)
        self.assertAlmostEqual(out4.fields_2d["sensible_heat_flux_wm2"].at(0, 0), -100.0)
        self.assertAlmostEqual(out4.fields_2d["precip_mm_hr"].at(0, 0), 2.9 / 3.0, places=4)

        # Sub-20 m lowest midpoint (dz_face_m = 30 m -> 15 m AGL) is rejected
        f_low = _synthetic_step(
            1_003_600,
            "2026-11-12T01:00:00Z",
            4,
            5,
            4,
            achfx=1.072e7,
            rainnc=1.6,
            i_rainnc=1,
            dz_face_m=30.0,
        )
        with self.assertRaises(ValueError):
            post_frame(base0, f_low, dom, sci)

        inv_p = [90_000.0 - 1_000.0 * k for k in range(4) for _ in range(20)]
        with self.assertRaises(ValueError):
            post_frame(
                base0,
                dataclasses.replace(
                    f001, p_hyd_pa=CompMass3D(Slab3DF32.from_values(4, 4, 5, inv_p))
                ),
                dom,
                sci,
            )

    def test_gross_surface_and_cloud_mutations_fail_before_clipping(self) -> None:
        prod_id = sorted((ROOT / "config" / "products").glob("*.yaml"))[0].stem
        bundle = load_bundle(ROOT / "config", prod_id)
        dom = dataclasses.replace(
            bundle.domain,
            e_we=6,
            e_sn=5,
            bdy_trim_cells=1,
            e_vert=5,
            exported_levels_k=3,
            min_bl_levels_2km_agl=3,
        )
        sci = dataclasses.replace(bundle.science, base_temp_k=290.0)
        f000 = _synthetic_step(
            1_000_000, "2026-11-12T00:00:00Z", 4, 5, 4, achfx=1.0e7, rainnc=98.0, i_rainnc=0
        )
        base0 = build_accum_baseline(f000, trim=1)
        f001 = _synthetic_step(
            1_003_600, "2026-11-12T01:00:00Z", 4, 5, 4, achfx=1.072e7, rainnc=1.6, i_rainnc=1
        )

        def mass2(value: float) -> CompMass2D:
            return CompMass2D(Slab2DF32.from_values(4, 5, [value] * 20))

        def mass3(value: float) -> CompMass3D:
            return CompMass3D(Slab3DF32.from_values(4, 4, 5, [value] * 80))

        with self.subTest(field="q2_kgkg"), self.assertRaises(ValueError):
            post_frame(base0, dataclasses.replace(f001, q2_kgkg=mass2(-0.1)), dom, sci)
        with self.subTest(field="ustar_mps"), self.assertRaises(ValueError):
            post_frame(base0, dataclasses.replace(f001, ustar_mps=mass2(-3.0)), dom, sci)
        with self.assertRaises(ValueError):
            post_frame(base0, dataclasses.replace(f001, cldfra=mass3(1.2)), dom, sci)
        with self.assertRaises(ValueError):
            post_frame(
                base0,
                dataclasses.replace(
                    f001,
                    q2_kgkg=mass2(-0.1),
                    ustar_mps=mass2(-3.0),
                    cldfra=mass3(1.2),
                ),
                dom,
                sci,
            )
        for undershoot in (-5e-5, -1.2e-3):
            out, _ = post_frame(
                base0, dataclasses.replace(f001, q2_kgkg=mass2(undershoot)), dom, sci
            )
            self.assertEqual(out.fields_2d["spfh_2m_kgkg"].at(0, 0), 0.0)


if __name__ == "__main__":
    unittest.main()
