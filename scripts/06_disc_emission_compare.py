"""圆盘光源的发光特性对比：朗伯 vs NA=0.01 窄发散角，以及镜头外围「围挡」的作用。

四个算例（源都是 Ø150 mm 圆盘，辐亮度 L=1 W/(m²·sr)，位于镜头前 300 mm）：
  A. 朗伯      + 有围挡   -> 只有折射成像分量
  B. 朗伯      + 无围挡   -> 成像 + 直射杂光
  C. NA=0.01   + 有围挡   -> 只有折射成像分量
  D. NA=0.01   + 无围挡   -> 成像 + 直射杂光

围挡模型：镜头外围是一块不透明的环形挡板（内孔 = 前组通光口径 8.85 mm），
所以任何"绕过镜头"的光线都被挡住。关掉围挡时，这些光线按直线打到像面上，
由 src/lenssim/straylight.py 的解析式单独统计（与顺序追迹的成像分量不重复）。

运行：
  conda run -n lenssim python scripts/06_disc_emission_compare.py --rays 8e6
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
from lenssim.straylight import direct_irradiance  # noqa: E402
from lenssim.tracer import trace  # noqa: E402

from matplotlib.colors import LogNorm  # noqa: E402


def spot_stats(system, src, rng, n=300_000) -> dict:
    """直接从光线落点算弥散斑统计（不受分箱噪声影响）。"""
    z_ep, r_ep = system.entrance_pupil(550.0, 300.0)
    origin, dirs, w = src.sample(n, z_ep, r_ep, rng, n_total=n)
    res = trace(system, origin, dirs, 550.0)
    ok = res.alive
    if ok.sum() < 10:
        return {}
    x, y = res.hit[ok, 0], res.hit[ok, 1]
    xc, yc = x - x.mean(), y - y.mean()
    rms = analysis.weighted_rms_radius(xc, yc)
    radii, ee = analysis.encircled_energy(xc, yc, None, n_radii=400)
    r50 = float(np.interp(0.5, ee, radii))
    r80 = float(np.interp(0.8, ee, radii))
    return {
        "n_rays": int(ok.sum()),
        "n_total": int(n),
        "rms_um": rms * 1e3,
        "r50_um": r50 * 1e3,
        "r80_um": r80 * 1e3,
        "centroid_mm": [float(x.mean()), float(y.mean())],
        "hit_frac": float(ok.mean()),
    }


def main() -> int:
    p = base_parser("圆盘光源发光特性对比（朗伯 vs NA=0.01）+ 围挡作用")
    p.add_argument("--diameter", type=float, default=150.0, help="圆盘直径 mm")
    p.add_argument("--bin-mm", type=float, default=0.25, help="全画幅探测器分箱")
    p.add_argument("--spot-bin-um", type=float, default=20.0, help="窄角度成像光斑的分箱 (um)")
    p.add_argument("--spot-half-mm", type=float, default=2.5, help="窄角度成像光斑视窗半宽 (mm)")
    args = p.parse_args()

    WL, OD, L = args.wavelength_nm, args.object_distance, 1.0
    spectrum = Spectrum.parse(args.spectrum)
    system = load_system()
    system.solve_image_distance(WL, OD)
    pd = system.paraxial_data(WL, OD)
    m = pd["magnification"]
    z_ep, r_ep = system.entrance_pupil(WL, OD)
    r_front = float(system.surfaces[0].semi_aperture)
    d_src = args.diameter

    # 窄角度下"能进镜头"的源区半径：d*tan(u) + 入瞳半径
    u_src = float(np.arcsin(0.01))
    domain = float(OD * np.tan(u_src) + r_ep * 1.05)
    print("=" * 88)
    print(f"圆盘源 Ø{d_src:.0f} mm @ {OD:.0f} mm, L={L} W/(m²·sr), λ={spectrum.describe()}")
    print(f"  像距 {system.image_distance:.4f} mm, m={m:.5f}, 入瞳 r={r_ep:.3f} mm, "
          f"前组通光半径 {r_front:.2f} mm")
    print(f"  NA=0.01 -> 发光半角 {np.rad2deg(u_src):.3f}°，能进镜头的源区半径 ≈ {domain:.2f} mm")
    print("=" * 88)

    lam = LambertianSource(plane_z=-OD, radiance=L, shape="disc", diameter=d_src)
    nar = LambertianSource(plane_z=-OD, radiance=L, shape="disc", diameter=d_src,
                           emission_na=0.01, domain_radius=domain)

    # ---------------- 成像分量（顺序追迹）
    def run_image(src, det, n, seed):
        rng = np.random.default_rng(seed)
        return run_monte_carlo(system, src, spectrum, det, n, rng, OD, wl_ref=WL)

    det_lam = Detector(x_limits=(-18.0, 18.0), y_limits=(-12.0, 12.0), bin_size=args.bin_mm)
    mc_lam = run_image(lam, det_lam, int(args.rays), 201)

    sh = args.spot_half_mm
    det_nar = Detector(x_limits=(-sh, sh), y_limits=(-sh, sh), bin_size=args.spot_bin_um * 1e-3)
    mc_nar = run_image(nar, det_nar, int(args.rays * 0.5), 202)

    E_lam = det_lam.irradiance()
    E_nar = det_nar.irradiance()
    E_lam_c = float(E_lam[np.abs(det_lam.centers_y) < 1.5, :][:, np.abs(det_lam.centers_x) < 1.5].mean())
    E_nar_c = float(E_nar[np.abs(det_nar.centers_y) < 0.15, :][:, np.abs(det_nar.centers_x) < 0.15].mean())

    # 成像光斑的弥散/圈入统计
    st_lam = spot_stats(system, lam, np.random.default_rng(203), n=150_000)
    st_nar = spot_stats(system, nar, np.random.default_rng(204), n=150_000)

    # ---------------- 直射杂光（解析）
    det_f = Detector(x_limits=(-18.0, 18.0), y_limits=(-12.0, 12.0), bin_size=args.bin_mm)
    d_lam = direct_irradiance(system, det_f, lam, baffle=False, n_samples=600,
                              rng=np.random.default_rng(301))
    d_nar = direct_irradiance(system, det_f, nar, baffle=False, n_samples=600,
                              rng=np.random.default_rng(302))
    E_dir_lam, E_dir_nar = d_lam["E"], d_nar["E"]
    dir_lam_c = float(E_dir_lam[np.abs(det_f.centers_y) < 1.5, :][:, np.abs(det_f.centers_x) < 1.5].mean())
    dir_nar_c = float(E_dir_nar[np.abs(det_f.centers_y) < 1.5, :][:, np.abs(det_f.centers_x) < 1.5].mean())

    p_img_lam = float(det_lam.total_power())
    p_img_nar = float(det_nar.total_power())
    p_dir_lam = d_lam["power"]
    p_dir_nar = d_nar["power"]

    print("\n[成像分量 · 顺序追迹]")
    print(f"  朗伯源  : 落在画幅 {mc_lam.power_detector / mc_lam.power_sampled * 100:5.2f}% 的抽样功率，"
          f"中心照度 {E_lam_c:.4e} W/m²，总功率 {p_img_lam:.3e} W")
    print(f"            弥散斑 RMS {st_lam.get('rms_um', float('nan')):.1f} um，"
          f"R50 {st_lam.get('r50_um', float('nan')):.1f} um（= 圆盘像的边缘）")
    print(f"  NA=0.01 : 落在视窗 {mc_nar.power_detector / mc_nar.power_sampled * 100:5.2f}% 的抽样功率，"
          f"中心照度 {E_nar_c:.4e} W/m²，总功率 {p_img_nar:.3e} W")
    print(f"            弥散斑 RMS {st_nar.get('rms_um', float('nan')):.1f} um，"
          f"R50 {st_nar.get('r50_um', float('nan')):.1f} um，"
          f"R80 {st_nar.get('r80_um', float('nan')):.1f} um")
    print(f"  中心照度比（NA0.01 / 朗伯）: {E_nar_c / E_lam_c:.3f}；"
          f"总成像功率比: {p_img_nar / p_img_lam:.3e}")

    print("\n[直射杂光 · 解析]")
    print(f"  朗伯源  : 中心 {dir_lam_c:.4e} W/m²，画幅平均 {E_dir_lam.mean():.4e}，"
          f"总功率 {p_dir_lam:.3e} W")
    print(f"  NA=0.01 : 中心 {dir_nar_c:.4e} W/m²，画幅平均 {E_dir_nar.mean():.4e}，"
          f"总功率 {p_dir_nar:.3e} W")
    print(f"  直射/成像 功率比：朗伯 {p_dir_lam / p_img_lam:.2f}×，NA0.01 {p_dir_nar / p_img_nar:.2f}×")

    summary = {
        "source_diameter_mm": d_src,
        "radiance": L,
        "image_distance_mm": system.image_distance,
        "magnification": m,
        "pupil_radius_mm": r_ep,
        "lens_clear_radius_mm": r_front,
        "narrow_emission": {
            "na": 0.01,
            "half_angle_deg": float(np.rad2deg(u_src)),
            "domain_radius_mm": domain,
        },
        "lambertian": {
            "image": {
                "E_center_W_per_m2": E_lam_c,
                "E_peak_W_per_m2": float(E_lam.max()),
                "power_W": p_img_lam,
                "detector_x_mm": [-18, 18], "detector_y_mm": [-12, 12],
                "bin_mm": args.bin_mm,
                "spot": st_lam,
                "rays_on_detector_pct": mc_lam.power_detector / mc_lam.power_sampled * 100,
            },
            "direct": {
                "E_center_W_per_m2": dir_lam_c,
                "E_mean_W_per_m2": float(E_dir_lam.mean()),
                "power_W": p_dir_lam,
                "shadowed_samples_pct": 100.0 * d_lam["shadowed"] / d_lam["samples"],
            },
            "direct_over_image_power": p_dir_lam / p_img_lam,
        },
        "narrow_na001": {
            "image": {
                "E_center_W_per_m2": E_nar_c,
                "E_peak_W_per_m2": float(E_nar.max()),
                "power_W": p_img_nar,
                "detector_half_mm": sh,
                "bin_um": args.spot_bin_um,
                "spot": st_nar,
                "rays_on_detector_pct": mc_nar.power_detector / mc_nar.power_sampled * 100,
            },
            "direct": {
                "E_center_W_per_m2": dir_nar_c,
                "E_mean_W_per_m2": float(E_dir_nar.mean()),
                "power_W": p_dir_nar,
                "shadowed_samples_pct": 100.0 * d_nar["shadowed"] / d_nar["samples"],
            },
            "direct_over_image_power": p_dir_nar / p_img_nar,
        },
        "with_baffle": "直射光被环形挡板完全遮挡（直射功率 = 0）",
        "sensor_total_power": {
            "lambertian_with_baffle_W": p_img_lam,
            "lambertian_without_baffle_W": p_img_lam + p_dir_lam,
            "na001_with_baffle_W": p_img_nar,
            "na001_without_baffle_W": p_img_nar + p_dir_nar,
        },
        "image_E_peak_ratio_na_vs_lambert": E_nar_c / E_lam_c,
        "image_power_ratio_na_vs_lambert": p_img_nar / p_img_lam,
    }
    save_json("disc_emission/disc_emission_summary.json", summary)
    det_lam.to_npz(str(Path(__file__).resolve().parents[1] / "results" / "disc_emission" / "disc_lambert_image.npz"))
    det_nar.to_npz(str(Path(__file__).resolve().parents[1] / "results" / "disc_emission" / "disc_na001_image.npz"))
    np.savez(
        Path(__file__).resolve().parents[1] / "results" / "disc_emission" / "disc_direct_stray.npz",
        E_lambert=E_dir_lam, E_na001=E_dir_nar,
        edges_x=det_f.edges_x, edges_y=det_f.edges_y,
    )

    # ============================================================ 图 1：两种发光特性的成像
    fig, axes = plt.subplots(1, 3, figsize=(16, 4.6), layout="constrained")
    ax = axes[0]
    im = ax.imshow(E_lam, origin="lower", cmap="inferno",
                   extent=[det_lam.centers_x[0], det_lam.centers_x[-1],
                           det_lam.centers_y[0], det_lam.centers_y[-1]],
                   norm=LogNorm(vmin=max(E_lam.max() * 1e-3, 1e-30), vmax=E_lam.max()))
    ax.set_xlabel("x (mm)")
    ax.set_ylabel("y (mm)")
    ax.set_title(f"朗伯源：像盘半径 {abs(m) * d_src / 2:.2f} mm")
    fig.colorbar(im, ax=ax, fraction=0.046, label="W/m²")

    ax = axes[1]
    im = ax.imshow(E_nar, origin="lower", cmap="inferno",
                   extent=[det_nar.centers_x[0], det_nar.centers_x[-1],
                           det_nar.centers_y[0], det_nar.centers_y[-1]],
                   norm=LogNorm(vmin=max(E_nar.max() * 1e-3, 1e-30), vmax=E_nar.max()))
    ax.set_xlabel("x (mm)")
    ax.set_ylabel("y (mm)")
    ax.set_title(f"NA=0.01 源：只成像中央 ±{domain:.1f} mm 源区")
    fig.colorbar(im, ax=ax, fraction=0.046, label="W/m²")

    ax = axes[2]
    rl, El = det_lam.center_row()
    rn, En = det_nar.center_row()
    ax.plot(rl, El, lw=1.3, label="朗伯源（全画幅，径向剖线）")
    ax.plot(rn, En, lw=1.6, label="NA=0.01（±2.5 mm 视窗）")
    ax.set_yscale("log")
    ax.set_xlabel("像面 x (mm)")
    ax.set_ylabel("W/m²")
    ax.set_title("成像分量剖面（围挡开启）")
    ax.grid(alpha=0.3, which="both")
    ax.legend(fontsize=8)
    fig.suptitle("圆盘光源的成像照度：朗伯 vs 窄发散角（NA=0.01）", fontsize=11)
    savefig(fig, "disc_emission/disc_emission_image.png")

    # ============================================================ 图 2：围挡的作用
    fig, axes = plt.subplots(1, 3, figsize=(16, 4.6), layout="constrained")
    ext = [det_f.centers_x[0], det_f.centers_x[-1], det_f.centers_y[0], det_f.centers_y[-1]]
    vmax = max(E_dir_lam.max(), E_dir_nar.max(), 1e-30)
    for ax, E, title in (
        (axes[0], E_dir_lam, f"朗伯源 · 无围挡：直射均值 {E_dir_lam.mean():.3e} W/m²"),
        (axes[1], E_dir_nar, f"NA=0.01 · 无围挡：直射均值 {E_dir_nar.mean():.3e} W/m²"),
    ):
        im = ax.imshow(E, origin="lower", cmap="magma", extent=ext,
                       norm=LogNorm(vmin=max(vmax * 1e-3, 1e-30), vmax=vmax))
        ax.set_xlabel("x (mm)")
        ax.set_ylabel("y (mm)")
        ax.set_title(title, fontsize=9)
        fig.colorbar(im, ax=ax, fraction=0.046, label="W/m²")
    axes[1].annotate("镜头自身的阴影\n（半径≈8.9 mm 内无直射光）", xy=(0.0, 0.0), xytext=(6, -46),
                     textcoords="offset points", fontsize=8, color="k", ha="left",
                     arrowprops=dict(arrowstyle="->", lw=0.8, color="k"))

    ax = axes[2]
    labels = ["朗伯\n成像", "朗伯\n直射", "NA0.01\n成像", "NA0.01\n直射"]
    vals = [p_img_lam, p_dir_lam, p_img_nar, p_dir_nar]
    bars = ax.bar(labels, vals, color=["C0", "C3", "C0", "C3"], width=0.62)
    ax.set_yscale("log")
    ax.set_ylim(1e-9, 3e-4)
    ax.set_ylabel("落在像面上的总功率 (W)")
    ax.set_title("无围挡时，直射光远大于成像光", fontsize=10)
    ax.tick_params(axis="x", labelsize=8)
    for b, v in zip(bars, vals):
        ax.annotate(f"{v:.2e}", (b.get_x() + b.get_width() / 2, v), ha="center", va="bottom",
                    fontsize=7, xytext=(0, 2), textcoords="offset points")
    ax.grid(alpha=0.3, axis="y", which="both")
    fig.suptitle("无围挡时的直射杂光（装上围挡后这部分恒为 0）", fontsize=11)
    savefig(fig, "disc_emission/disc_emission_baffle.png")

    # ============================================================ 图 3：围挡示意
    fig, ax = plt.subplots(figsize=(11, 3.6))
    from _common import draw_system

    draw_system(ax, system)
    # 挡板：镜头外围的环形不透明板（内孔 = 前组通光口径）
    z0 = system.z[0]
    for sgn in (-1, 1):
        ax.plot([z0, z0], [sgn * r_front, sgn * 16.0], color="k", lw=6.0, solid_capstyle="butt",
                zorder=6)
    ax.annotate("围挡：不透明环形挡板（内孔 = 前组通光口径 8.85 mm）",
                xy=(z0, -12.0), xytext=(18, -44), textcoords="offset points", fontsize=8,
                arrowprops=dict(arrowstyle="->", lw=0.8))
    # 直射示意：源面平行光绕过镜头，在挡板处被截断（无挡板时才会打到像面）
    for h in (10.0, 14.0, 18.0):
        ax.plot([-8, z0], [h, h], color="C3", lw=0.9, ls="-", alpha=0.9)
        ax.plot([z0, system.z[-1]], [h, h], color="C3", lw=0.8, ls=":", alpha=0.35)
        ax.plot([z0], [h], marker="x", ms=6, mew=1.6, color="k", zorder=7)
    ax.text(20.0, 24.0, "红色 = 绕过镜头的直射光；× 处被挡板截断\n点线 = 若没有挡板时，才会到达像面的路径",
            fontsize=8, color="C3", va="top")
    ax.set_xlim(-8, system.z[-1] + 4)
    ax.set_ylim(-30, 30)
    ax.set_xlabel("z (mm)")
    ax.set_ylabel("y (mm)")
    ax.set_title("围挡与直射光路径示意", fontsize=10)
    ax.grid(alpha=0.2)
    savefig(fig, "disc_emission/disc_emission_baffle_layout.png")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())