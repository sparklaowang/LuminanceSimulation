"""点光源（合焦）在像面的照度分布：几何弥散斑 + 可选衍射 PSF。

默认只做几何追迹；加 --diffraction 后再由波前 OPD 做 FFT 得到衍射 PSF 与 Airy 对比。

运行示例：
  conda run -n lenssim python scripts/02_point_source.py --rays 4e6
  conda run -n lenssim python scripts/02_point_source.py --rays 4e6 --diffraction
"""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))

from _common import base_parser, load_system, plt, save_json, savefig  # noqa: E402

from lenssim import analysis  # noqa: E402
from lenssim.detector import Detector  # noqa: E402
from lenssim.simulate import run_monte_carlo  # noqa: E402
from lenssim.sources import PointSource  # noqa: E402
from lenssim.spectrum import Spectrum  # noqa: E402
from lenssim.tracer import TraceSystem, trace  # noqa: E402


def main() -> int:
    p = base_parser("点光源（合焦）像面照度仿真")
    p.add_argument("--half-width-um", type=float, default=20.0, help="像面视窗半宽 (um)")
    p.add_argument("--bin-um", type=float, default=0.5, help="分箱尺寸 (um)")
    p.add_argument("--intensity", type=float, default=1.0, help="点光源强度 (W/sr)")
    p.add_argument("--diffraction", action="store_true", help="额外计算衍射 PSF（默认关闭）")
    p.add_argument("--n-pupil", type=int, default=112, help="衍射 PSF 的光瞳网格数")
    args = p.parse_args()

    WL, OD = args.wavelength_nm, args.object_distance
    spectrum = Spectrum.parse(args.spectrum)
    system = load_system()
    focus = system.solve_image_distance(WL, OD)
    pd = system.paraxial_data(WL, OD)
    na_img = pd["na_image_paraxial"]
    r_airy = analysis.airy_radius_first_zero(WL, na_img)

    print("=" * 78)
    print(f"点光源（合焦）| λ={spectrum.describe()}, 物距 {OD} mm, 像距 {system.image_distance:.4f} mm")
    print(f"  像方 NA'={na_img:.5f}, 工作 F/#={1 / (2 * na_img):.4f}, Airy 首暗环半径 {r_airy:.3f} um")
    print("=" * 78)

    # ---------------- 几何蒙特卡洛
    src = PointSource(position=(0.0, 0.0, -OD), intensity=args.intensity)
    hw = args.half_width_um * 1e-3  # mm
    det = Detector(x_limits=(-hw, hw), y_limits=(-hw, hw), bin_size=args.bin_um * 1e-3)
    rng = np.random.default_rng(args.seed)
    mc = run_monte_carlo(system, src, spectrum, det, int(args.rays), rng, OD, wl_ref=WL)

    z_ep, r_ep = system.entrance_pupil(WL, OD)
    p_source = src.emitted_power(z_ep, r_ep)
    E = det.irradiance()
    E_peak = float(E.max())
    xs, ys = det.centers_x * 1e3, det.centers_y * 1e3  # um

    # 弥散斑统计（用光线坐标，避免分箱离散化）
    # 重新抽一批小样本统计 RMS 半径（省内存，且与探测器的采样独立）
    rng2 = np.random.default_rng(args.seed + 1)
    n_stat = 400_000
    origin, dirs, w = src.sample(n_stat, z_ep, r_ep, rng2)
    res = trace(system, origin, dirs, WL)
    ok = res.alive
    xr, yr = res.hit[ok, 0], res.hit[ok, 1]
    rms_r = analysis.weighted_rms_radius(xr, yr, w[ok])
    geo_r = float(np.hypot(xr, yr).max())
    cen = analysis.centroid(xr, yr, w[ok])
    radii, ee = analysis.encircled_energy(xr - cen[0], yr - cen[1], w[ok], n_radii=400, r_max=25e-3)
    ee_at_airy = float(np.interp(r_airy * 1e-3, radii, ee))

    print(f"  抽样 {mc.n_rays:.2e} 条，到达像面 {mc.n_alive / mc.n_rays * 100:.2f}%")
    print(f"  点光源投向入瞳的功率 {p_source:.6e} W；落在 {hw * 2 * 1e3:.0f} um 视窗内 "
          f"{mc.power_detector:.6e} W（{mc.power_detector / p_source * 100:.2f}%）")
    print(f"  峰值辐照度 {E_peak:.4e} W/m^2")
    print(f"  几何弥散斑：RMS 半径 {rms_r * 1e3:.3f} um，最大半径 {geo_r * 1e3:.3f} um")
    print(f"  Airy 半径（{r_airy:.2f} um）内的几何圈入能量 {ee_at_airy * 100:.1f}%")
    print(f"  分箱典型相对噪声 ~{100 * np.sqrt(np.mean(det.relative_noise()[det.counts > 5] ** 2)):.2f}%")

    summary = {
        "wavelength_nm": WL,
        "spectrum": spectrum.describe(),
        "object_distance_mm": OD,
        "image_distance_mm": system.image_distance,
        "image_distance_paraxial_mm": focus["image_distance_paraxial"],
        "na_image": na_img,
        "f_number_working": 1 / (2 * na_img),
        "airy_radius_um": r_airy,
        "n_rays": mc.n_rays,
        "rays_on_image_pct": mc.n_alive / mc.n_rays * 100,
        "power_source_to_pupil_W": p_source,
        "power_on_detector_W": mc.power_detector,
        "peak_irradiance_W_per_m2": E_peak,
        "geom_rms_radius_um": rms_r * 1e3,
        "geom_max_radius_um": geo_r * 1e3,
        "encircled_energy_at_airy_radius_pct": ee_at_airy * 100,
        "blocked_by_surface": mc.blocked,
    }
    det.to_npz(str(Path(__file__).resolve().parents[1] / "results" / "point_source" / "point_source_geom.npz"))
    det.to_csv(str(Path(__file__).resolve().parents[1] / "results" / "point_source" / "point_source_geom.csv"))
    # 径向剖面也存一份 CSV（几何 vs 理论 Airy），便于外部复核
    _rr = np.linspace(0.0, 20.0, 201)
    np.savetxt(
        Path(__file__).resolve().parents[1] / "results" / "point_source" / "point_source_profile.csv",
        np.column_stack([
            _rr,
            np.interp(_rr, radii * 1e3, ee * 100.0),
            analysis.airy_encircled_energy(_rr, WL, na_img) * 100.0,
            analysis.airy_intensity(_rr, WL, na_img),
        ]),
        delimiter=",",
        header="radius_um,EE_geom_pct,EE_airy_pct,airy_normalized_intensity",
        comments="",
        fmt="%.6e",
    )

    # ---------------- 可选：衍射 PSF
    diff_out = None
    if args.diffraction:
        from lenssim import diffraction

        print("  扫描像距找衍射最佳焦（Strehl 最大）...")
        t_coarse, _ = diffraction.focus_scan(
            system, WL, OD, system.image_distance, half_range=1.5, n_steps=13, n_pupil=40
        )
        t_best, table = diffraction.focus_scan(
            system, WL, OD, t_coarse, half_range=0.3, n_steps=13, n_pupil=48
        )
        for t, s in table:
            print(f"    像距 {t:8.4f} mm -> Strehl {s:.4f}")
        shift = t_best - system.image_distance
        print(f"  衍射最佳像距 {t_best:.4f} mm（相对几何最佳焦 {shift:+.4f} mm）")
        system.image_distance = t_best
        print("  计算波前 OPD -> 衍射 PSF ...")
        diff_out = diffraction.evaluate_focus(system, WL, OD, n_pupil=args.n_pupil)
        grid = diff_out["grid"]
        coord = diff_out["coord_um"]
        radii_d, ee_d = diffraction.encircled_energy_psf(diff_out["psf"], diff_out["dx_um"])
        print(f"  出瞳：z={diff_out['z_xp']:.3f} mm, r={diff_out['r_xp']:.4f} mm, z_ref={diff_out['z_ref']:.3f} mm")
        print(f"  RMS 波像差 {diff_out['rms_opd_waves']:.4f} λ；Strehl = {diff_out['strehl']:.4f}")
        print(f"  Airy 半径（由有效光瞳反推）{diff_out['airy_radius_um']:.3f} um")
        summary.update({
            "diffraction_enabled": True,
            "best_focus_image_distance_mm": t_best,
            "focus_shift_vs_geometric_mm": shift,
            "strehl_scan": table,
            "rms_wavefront_waves": diff_out["rms_opd_waves"],
            "strehl": diff_out["strehl"],
            "airy_radius_from_exit_pupil_um": diff_out["airy_radius_um"],
            "psf_ee_at_airy_pct": float(np.interp(diff_out["airy_radius_um"], radii_d, ee_d)) * 100,
        })
        np.savez(
            Path(__file__).resolve().parents[1] / "results" / "point_source" / "point_source_diffraction.npz",
            psf=diff_out["psf"], psf_ideal=diff_out["psf_ideal"], coord_um=coord,
            opd_mm=grid["opd_mm"], U=grid["U"], V=grid["V"], mask=grid["mask"],
        )

    save_json("point_source/point_source_summary.json", summary)

    # ---------------- 画图
    ncol = 3
    fig, axes = plt.subplots(1, ncol, figsize=(15.5, 4.6))

    ax = axes[0]
    from matplotlib.colors import LogNorm

    im = ax.imshow(
        E, origin="lower", extent=[xs[0], xs[-1], ys[0], ys[-1]], cmap="inferno",
        norm=LogNorm(vmin=max(E.max() * 1e-3, 1e-30), vmax=E.max()),
    )
    ax.set_xlabel("x (um)")
    ax.set_ylabel("y (um)")
    ax.set_title("几何弥散斑辐照度（点光源合焦，log 色标）")
    cb = fig.colorbar(im, ax=ax, fraction=0.046)
    cb.set_label("W/m²")

    ax = axes[1]
    rr = np.linspace(0, 20, 400)
    airy = analysis.airy_intensity(rr, WL, na_img)
    # 几何 PSF 的径向平均
    det_r = np.hypot(det.centers_x[:, None], det.centers_y[None, :])
    edges = np.linspace(0, 20e-3, 60)
    idx = np.clip(np.digitize(det_r.ravel(), edges) - 1, 0, edges.size - 2)
    prof = np.zeros(edges.size - 1)
    cnt = np.zeros(edges.size - 1)
    np.add.at(prof, idx, E.ravel())
    np.add.at(cnt, idx, 1.0)
    prof = prof / np.maximum(cnt, 1)
    prof = prof / prof.max()
    centers = 0.5 * (edges[:-1] + edges[1:]) * 1e3
    ax.plot(centers, prof, "o-", ms=3, lw=1.2, label="几何追迹（径向平均）")
    ax.plot(rr, airy, "--", lw=1.2, label=f"理想 Airy（NA'={na_img:.3f}）")
    ax.axvline(r_airy, color="0.6", ls=":", lw=1)
    ax.set_xlabel("半径 (um)")
    ax.set_ylabel("归一化照度")
    ax.set_title("径向分布：几何 vs 衍射极限")
    ax.legend(fontsize=8)
    ax.grid(alpha=0.3)

    ax = axes[2]
    ax.plot(radii * 1e3, ee * 100, lw=1.6, label="几何追迹")
    ax.plot(rr, analysis.airy_encircled_energy(rr, WL, na_img) * 100, "--", lw=1.2, label="理想 Airy")
    ax.axvline(r_airy, color="0.6", ls=":", lw=1)
    ax.annotate(f"Airy 半径 {r_airy:.2f} um\n圈入 {ee_at_airy * 100:.1f}%", (r_airy, ee_at_airy * 100),
                textcoords="offset points", xytext=(8, -22), fontsize=8)
    ax.set_xlim(0, 20)
    ax.set_xlabel("半径 (um)")
    ax.set_ylabel("圈入能量 (%)")
    ax.set_title("圈入能量（几何 vs 衍射极限）")
    ax.legend(fontsize=8)
    ax.grid(alpha=0.3)

    if diff_out is not None:
        fig2, ax2 = plt.subplots(1, 2, figsize=(11, 4.6))
        sel = np.abs(diff_out["coord_um"]) <= 4 * r_airy
        psf = diff_out["psf"][np.ix_(sel, sel)]
        ext = [diff_out["coord_um"][sel][0], diff_out["coord_um"][sel][-1]] * 2
        im = ax2[0].imshow(psf, origin="lower", extent=ext, cmap="inferno",
                           norm=LogNorm(vmin=psf.max() * 1e-4, vmax=psf.max()))
        ax2[0].set_title(f"衍射 PSF（Strehl={diff_out['strehl']:.3f}, RMS WFE="
                         f"{diff_out['rms_opd_waves']:.3f} λ）")
        ax2[0].set_xlabel("x (um)")
        ax2[0].set_ylabel("y (um)")
        fig2.colorbar(im, ax=ax2[0], fraction=0.046, label="归一化强度")
        from lenssim.diffraction import radial_profile

        pr, pv = radial_profile(diff_out["psf"], coord, n_bins=240, r_max=21.0)
        na_eff = diff_out["r_eff_um"] / (diff_out["z_ref"] * 1e3)
        ax2[1].plot(pr, pv / pv.max(), lw=1.4, label="实际（含像差）")
        ax2[1].plot(pr, analysis.airy_intensity(pr, WL, na_eff), "--", lw=1.2,
                    label="理想 Airy（同光瞳半径）")
        ax2[1].set_yscale("log")
        ax2[1].set_ylim(1e-5, 1.2)
        ax2[1].set_xlabel("半径 (um)")
        ax2[1].set_ylabel("归一化强度")
        ax2[1].set_title("衍射 PSF 径向分布（log）")
        ax2[1].legend(fontsize=8)
        ax2[1].grid(alpha=0.3)
        savefig(fig2, "point_source/point_source_diffraction.png")

    fig.suptitle(f"点光源（合焦）像面照度 | λ={WL:.0f} nm | 物距 {OD:.0f} mm | "
                 f"像方 NA'={na_img:.3f}", fontsize=11)
    savefig(fig, "point_source/point_source_geom.png")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())