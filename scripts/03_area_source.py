"""朗伯面光源成像的像面照度分布（两种布置）：

  A. 大面积均匀朗伯源（260 x 200 mm，充满 135FF 画幅）-> 相对照度 / 渐晕 / cos^4 对比
  B. 直径 150 mm 的朗伯圆盘（0.19x 缩小成像，像盘约 28.5 mm）-> 成像边缘与照度一致性

运行示例：
  conda run -n lenssim python scripts/03_area_source.py --rays 1.6e7
  conda run -n lenssim python scripts/03_area_source.py --rays 8e6 --case A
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
from lenssim.sources import LambertianSource  # noqa: E402
from lenssim.spectrum import Spectrum  # noqa: E402


def radial_average(E, xs, ys, n_bins=90, r_max=None):
    """环平均：返回 (r, E(r), 每环像元数)。"""
    X, Y = np.meshgrid(xs, ys)
    R = np.hypot(X, Y).ravel()
    V = E.ravel()
    r_max = float(R.max()) if r_max is None else float(r_max)
    edges = np.linspace(0.0, r_max, n_bins + 1)
    idx = np.clip(np.digitize(R, edges) - 1, 0, n_bins - 1)
    s = np.zeros(n_bins)
    c = np.zeros(n_bins)
    np.add.at(s, idx, V)
    np.add.at(c, idx, 1.0)
    centers = 0.5 * (edges[:-1] + edges[1:])
    with np.errstate(invalid="ignore", divide="ignore"):
        prof = s / c
    return centers, prof, c


def fill_empty(centers, prof, cnt):
    """环太窄时会有空环，用邻近值线性插补，避免 0 值污染均值与曲线。"""
    have = cnt > 0
    return np.interp(centers, centers[have], prof[have]), have


def main() -> int:
    p = base_parser("朗伯面光源成像的像面照度分布")
    p.add_argument("--case", default="AB", help="A=大面积源, B=圆盘源, AB=两者都做")
    p.add_argument("--radiance", type=float, default=1.0, help="辐亮度 L (W/(m^2 sr))")
    p.add_argument("--bin-mm", type=float, default=0.25)
    p.add_argument("--skip-small-aperture-check", action="store_true",
                   help="跳过\"缩小光阑 -> cos^4 极限\"的对照算例")
    args = p.parse_args()

    WL, OD = args.wavelength_nm, args.object_distance
    spectrum = Spectrum.parse(args.spectrum)
    system = load_system()
    focus = system.solve_image_distance(WL, OD)
    pd = system.paraxial_data(WL, OD)
    na_img = pd["na_image_paraxial"]
    m = pd["magnification"]
    E_theory = analysis.on_axis_irradiance_luminance(args.radiance, na_img)
    t_img = system.image_distance

    print("=" * 78)
    print(f"朗伯面光源成像 | λ={spectrum.describe()} | 物距 {OD} mm | 像距 {t_img:.4f} mm")
    print(f"  放大率 m={m:.5f}，像方 NA'={na_img:.5f}，轴上理论辐照度 pi*L*sin^2u' = {E_theory:.6e} W/m^2")
    print("=" * 78)

    summary = {
        "wavelength_nm": WL,
        "spectrum": spectrum.describe(),
        "object_distance_mm": OD,
        "image_distance_mm": t_img,
        "magnification": m,
        "na_image": na_img,
        "radiance_W_per_m2_sr": args.radiance,
        "on_axis_theory_W_per_m2": E_theory,
    }

    # ============================================================ A. 大面积源
    if "A" in args.case.upper():
        print("\n[A] 大面积均匀朗伯源 260 x 200 mm（充满 135FF 画幅）")
        src = LambertianSource(plane_z=-OD, radiance=args.radiance, shape="rect", size=(260.0, 200.0))
        det = Detector(x_limits=(-18.0, 18.0), y_limits=(-12.0, 12.0), bin_size=args.bin_mm)
        rng = np.random.default_rng(args.seed)
        mc = run_monte_carlo(system, src, spectrum, det, int(args.rays), rng, OD, wl_ref=WL)

        E = det.irradiance()
        xs, ys = det.centers_x, det.centers_y
        X, Y = np.meshgrid(xs, ys)
        R_cell = np.hypot(X, Y)
        E_center = float(E[R_cell < 1.5].mean())  # r<1.5 mm 平均，抗噪
        na_eff = float(np.sqrt(E_center / (np.pi * args.radiance)))
        # 画幅内 min/max 用 3x3 平滑后的图，避免单像元统计噪声
        from scipy.ndimage import uniform_filter

        E_s = uniform_filter(E, size=3)
        inner = E_s[2:-2, 2:-2]

        r_ring, E_ring, cnt = radial_average(E, xs, ys, n_bins=90)
        E_ring_f, have = fill_empty(r_ring, E_ring, cnt)
        rel_ring = E_ring_f / E_center

        theta_img = np.arctan(r_ring / t_img)
        cos4_img = np.cos(theta_img) ** 4
        cos2_img = np.cos(theta_img) ** 2
        theta_obj = np.arctan((r_ring / abs(m)) / OD)
        cos4_obj = np.cos(theta_obj) ** 4

        half_diag = float(np.hypot(18.0, 12.0))
        in_frame = r_ring <= half_diag * 1.02
        i70 = int(np.argmin(np.abs(r_ring - 0.7 * half_diag)))
        i100 = int(np.argmin(np.abs(r_ring - half_diag)))

        print(f"  抽样 {mc.n_rays:.2e} 条；到达像面 {mc.n_alive / mc.n_rays * 100:.2f}%；"
              f"落在探测器内 {mc.power_detector / mc.power_sampled * 100:.2f}%")
        print(f"  轴上辐照度（实测）= {E_center:.6e} W/m^2，与近轴理论比 {E_center / E_theory * 100:.2f}%"
              f"（等效像方 NA'={na_eff:.5f}，近轴 {na_img:.5f}）")
        print(f"  0.7 视场 {r_ring[i70]:.2f} mm: 相对照度 {rel_ring[i70] * 100:.1f}%，"
              f"cos^4(θ') = {cos4_img[i70] * 100:.1f}%，cos^2(θ') = {cos2_img[i70] * 100:.1f}%")
        print(f"  全视场 {r_ring[i100]:.2f} mm: 相对照度 {rel_ring[i100] * 100:.1f}%，"
              f"cos^4(θ') = {cos4_img[i100] * 100:.1f}%，cos^2(θ') = {cos2_img[i100] * 100:.1f}%")
        print(f"  画幅内照度极差：min/max = {inner.min() / inner.max() * 100:.2f}%")
        print(f"  渐晕统计（被遮挡面->条数）：{mc.blocked}")

        summary["case_A"] = {
            "source": "rect 260x200 mm, 均匀朗伯",
            "detector": {"x_mm": [-18, 18], "y_mm": [-12, 12], "bin_mm": args.bin_mm},
            "n_rays": mc.n_rays,
            "rays_alive_pct": mc.n_alive / mc.n_rays * 100,
            "power_fraction_on_detector_pct": mc.power_detector / mc.power_sampled * 100,
            "E_center_W_per_m2": E_center,
            "E_center_over_paraxial_theory_pct": E_center / E_theory * 100,
            "na_image_effective_from_E": na_eff,
            "RI_at_07field_pct": float(rel_ring[i70] * 100),
            "RI_at_full_field_pct": float(rel_ring[i100] * 100),
            "cos4_at_full_field_pct": float(cos4_img[i100] * 100),
            "cos2_at_full_field_pct": float(cos2_img[i100] * 100),
            "cos4_object_at_full_field_pct": float(cos4_obj[i100] * 100),
            "frame_min_over_max_pct": float(inner.min() / inner.max() * 100),
            "blocked_by_surface": mc.blocked,
            "ring": {
                "r_mm": r_ring[have].tolist(),
                "RI": rel_ring[have].tolist(),
                "cos4_image": cos4_img[have].tolist(),
                "cos2_image": cos2_img[have].tolist(),
            },
        }
        det.to_npz(str(Path(__file__).resolve().parents[1] / "results" / "area_source" / "area_source_large.npz"))
        det.to_csv(str(Path(__file__).resolve().parents[1] / "results" / "area_source" / "area_source_large.csv"))

        # ---- 小孔径对照：光阑缩到 1/5，逼近 cos^4 成立的小孔径极限
        small = None
        if not args.skip_small_aperture_check:
            s_small = system.copy()
            si = s_small.stop_index
            s_small.surfaces[si].semi_aperture *= 0.2
            det_s = Detector(x_limits=(-18.0, 18.0), y_limits=(-12.0, 12.0), bin_size=args.bin_mm * 2)
            rng_s = np.random.default_rng(args.seed + 3)
            mc_s = run_monte_carlo(s_small, src, spectrum, det_s, int(args.rays * 0.12), rng_s, OD, wl_ref=WL)
            E_s = det_s.irradiance()
            xss, yss = det_s.centers_x, det_s.centers_y
            Xs, Ys = np.meshgrid(xss, yss)
            e0s = float(E_s[np.hypot(Xs, Ys) < 1.5].mean())
            r_s, prof_s, cnt_s = radial_average(E_s, xss, yss, n_bins=90)
            prof_sf, have_s = fill_empty(r_s, prof_s, cnt_s)
            small = {
                "stop_scale": 0.2,
                "na_image": s_small.paraxial_data(WL, OD)["na_image_paraxial"],
                "r_mm": r_s[have_s].tolist(),
                "RI": (prof_sf[have_s] / e0s).tolist(),
            }
            i_s = int(np.argmin(np.abs(r_s - 20.0)))
            print(f"  [小孔径对照] 光阑缩到 1/5（NA'={small['na_image']:.5f}）: "
                  f"r={r_s[i_s]:.1f} mm 处 RI={prof_sf[i_s] / e0s * 100:.1f}%，"
                  f"cos^4={cos4_img[i_s] * 100:.1f}% -> cos^4 属于小孔径极限")
            summary["case_A"]["small_aperture_check"] = small

        # ---------------- 图
        fig, axes = plt.subplots(1, 3, figsize=(16, 4.4))
        ax = axes[0]
        im = ax.imshow(E, origin="lower", extent=[xs[0], xs[-1], ys[0], ys[-1]], cmap="inferno")
        ax.set_xlabel("x (mm)")
        ax.set_ylabel("y (mm)")
        ax.set_title("像面辐照度（大面积朗伯源，36×24 mm）")
        fig.colorbar(im, ax=ax, fraction=0.046, label="W/m²")

        ax = axes[1]
        row_x, row_E = det.center_row()
        col_y, col_E = det.center_column()

        def smooth(v, k=7):
            pad = k // 2
            vp = np.pad(v, pad, mode="edge")
            return np.convolve(vp, np.ones(k) / k, mode="valid")

        ax.plot(row_x, smooth(row_E) / E_center, lw=1.2, label="水平剖线 (y=0，7 点平滑)")
        ax.plot(col_y, smooth(col_E) / E_center, lw=1.0, ls="--", label="垂直剖线 (x=0)")
        ax.set_xlabel("像面坐标 (mm)")
        ax.set_ylabel("相对照度（归一化到轴上）")
        ax.set_title(f"过像面中心的剖线（单像元统计噪声 ~{100 / np.sqrt(det.counts.max()):.1f}%）")
        ax.grid(alpha=0.3)
        ax.legend(fontsize=8)

        ax = axes[2]
        ax.plot(r_ring[have], rel_ring[have] * 100, "o-", ms=3, lw=1.4, label="蒙特卡洛实测（全孔径）")
        if small is not None:
            ax.plot(small["r_mm"], np.asarray(small["RI"]) * 100, "-", lw=1.4, color="C4",
                    label=f"光阑缩到 1/5（NA'={small['na_image']:.3f}）")
        ax.plot(r_ring[in_frame & have], cos4_img[in_frame & have] * 100, "--", lw=1.2,
                label="cos⁴θ'（像方视角，小孔径极限）")
        ax.plot(r_ring[in_frame & have], cos2_img[in_frame & have] * 100, ":", lw=1.2,
                label="cos²θ'（上界参考）")
        ax.axvline(half_diag, color="0.6", lw=1, ls="-.")
        ax.annotate("画幅半对角 21.6 mm", (half_diag, 100), textcoords="offset points", xytext=(-8, -16),
                    ha="right", fontsize=8)
        ax.set_xlim(0, 24)
        ax.set_xlabel("像面半径 (mm)")
        ax.set_ylabel("相对照度 (%)")
        ax.set_title("相对照度 vs cos⁴ 定律")
        ax.grid(alpha=0.3)
        ax.legend(fontsize=7, loc="lower left")
        fig.suptitle(f"朗伯大面积源：轴上 {E_center:.4e} W/m²（近轴理论 {E_theory:.4e}，"
                     f"{E_center / E_theory * 100:.1f}%）", fontsize=11)
        savefig(fig, "area_source/area_source_large_map.png")

    # ============================================================ B. 圆盘源
    if "B" in args.case.upper():
        d_src = 150.0
        r_src_img = abs(m) * d_src / 2.0
        print(f"\n[B] 朗伯圆盘源 直径 {d_src} mm（成像缩小，像盘半径约 {r_src_img:.2f} mm）")
        src = LambertianSource(plane_z=-OD, radiance=args.radiance, shape="disc", diameter=d_src)
        hw = float(r_src_img + 2.0)
        det = Detector(x_limits=(-hw, hw), y_limits=(-hw, hw), bin_size=0.05)
        rng = np.random.default_rng(args.seed + 7)
        mc = run_monte_carlo(system, src, spectrum, det, int(args.rays * 0.75), rng, OD, wl_ref=WL)

        E = det.irradiance()
        xs, ys = det.centers_x, det.centers_y
        X, Y = np.meshgrid(xs, ys)
        R = np.hypot(X, Y)
        E_in = float(E[R < 0.7 * r_src_img].mean())
        r_ring, E_ring, cnt = radial_average(E, xs, ys, n_bins=120, r_max=hw)
        E_ring_f, have = fill_empty(r_ring, E_ring, cnt)

        # 用细环平均量边缘过渡（环平均的统计量远大于单行剖面，噪声 ~0.5%）
        r_f, E_f, c_f = radial_average(E, xs, ys, n_bins=1200, r_max=hw)
        E_ff, have_f = fill_empty(r_f, E_f, c_f)
        prof_f = E_ff / E_in
        sel = (r_f > 0.97 * r_src_img) & (r_f < 1.03 * r_src_img) & have_f
        xr, pr = r_f[sel], prof_f[sel]
        if xr.size > 8:
            pr_s = np.convolve(pr, np.ones(3) / 3.0, mode="same")
            r90 = float(np.interp(0.9, pr_s[::-1], xr[::-1]))
            r50 = float(np.interp(0.5, pr_s[::-1], xr[::-1]))
            r10 = float(np.interp(0.1, pr_s[::-1], xr[::-1]))
            width_um = abs(r10 - r90) * 1e3
        else:
            r90 = r50 = r10 = width_um = float("nan")
        print(f"  抽样 {mc.n_rays:.2e} 条；落在探测器内 {mc.power_detector / mc.power_sampled * 100:.2f}%")
        print(f"  像盘内平均辐照度 {E_in:.6e} W/m^2（近轴理论 {E_theory:.6e}，{E_in / E_theory * 100:.2f}%）")
        print(f"  像盘边缘 50% 半径约 {r50:.3f} mm，理论 |m|*R_src = {r_src_img:.3f} mm")
        print(f"  边缘 10%-90% 过渡宽度 {width_um:.1f} um（受 0.05 mm 分箱与 ~20 um 弥散斑限制）")

        summary["case_B"] = {
            "source": f"disc d={d_src} mm, 均匀朗伯",
            "detector": {"half_width_mm": hw, "bin_mm": 0.05},
            "n_rays": mc.n_rays,
            "E_inside_W_per_m2": E_in,
            "E_inside_over_paraxial_theory_pct": E_in / E_theory * 100,
            "image_disc_radius_measured_mm": r50,
            "image_disc_radius_theory_mm": r_src_img,
            "edge_transition_10_90_um": width_um,
            "blocked_by_surface": mc.blocked,
        }
        det.to_npz(str(Path(__file__).resolve().parents[1] / "results" / "area_source" / "area_source_disc.npz"))

        fig, axes = plt.subplots(1, 2, figsize=(11.5, 4.6))
        ax = axes[0]
        im = ax.imshow(E, origin="lower", extent=[xs[0], xs[-1], ys[0], ys[-1]], cmap="inferno")
        ax.set_xlabel("x (mm)")
        ax.set_ylabel("y (mm)")
        ax.set_title(f"圆盘源（Ø{d_src:.0f} mm）的像面照度")
        fig.colorbar(im, ax=ax, fraction=0.046, label="W/m²")

        ax = axes[1]
        row_x, row_E = det.center_row()
        ax.plot(row_x, row_E, lw=1.0, label="中心行剖面 (y=0)")
        ax.plot(r_ring[have], E_ring_f[have], lw=1.4, ls="--", label="环平均")
        ax.axhline(E_in, color="0.5", ls=":", lw=1, label="像盘内平均")
        ax.axhline(E_theory, color="C3", ls="--", lw=1, label="pi*L*sin²u' 近轴理论")
        ax.axvline(r_src_img, color="C2", ls="-.", lw=1, label=f"|m|·R_src = {r_src_img:.2f} mm")
        ax.set_xlim(0, hw)
        ax.set_xlabel("像面半径 (mm)")
        ax.set_ylabel("W/m²")
        ax.set_title("径向剖面：像盘边缘")
        ax.grid(alpha=0.3)
        ax.legend(fontsize=8)
        fig.suptitle(f"圆盘朗伯源的缩小成像（m={m:.3f}，像盘半径 {r_src_img:.2f} mm）", fontsize=11)
        savefig(fig, "area_source/area_source_disc_map.png")

    save_json("area_source/area_source_summary.json", summary)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())