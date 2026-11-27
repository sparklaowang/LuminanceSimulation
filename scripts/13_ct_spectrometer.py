"""13 · Czerny-Turner 光谱仪：离轴非顺序追迹 + 2856 K 焦面辐照度仿真。

光路（xz 平面，y 为狭缝高度方向，非色散）::

    狭缝 ──► M1(球面 f) ──► 平面光栅 ──► M2(球面 f) ──► 焦面探测器

与 01–12 号脚本的区别：那些走 :mod:`lenssim.tracer` 的**共轴顺序**内核（球心
落在光轴上、面按厚度串联、旋转对称）。Czerny-Turner 是离轴、非旋转对称系统，
这里改走 :mod:`lenssim.optics3d`：每个元件带完整姿态 ``(x, z, ry)``，光路顺序
由 ``order="sequential"``（确定序列）或 ``order="nearest"``（真正的非顺序最近
交点）决定，后者可用来暴露鬼像与漏光。

辐射度量与其它脚本同一套（天线定理 / area-to-area），所以输出仍是绝对量：
焦面辐照度 W/m²、光谱功率密度 W/nm、透过率、照度 lx。

用法::

    python scripts/13_ct_spectrometer.py                     # 2856 K 黑体
    python scripts/13_ct_spectrometer.py --trace-order nearest   # 非顺序对照
    python scripts/13_ct_spectrometer.py --groove 1200 --focal 150 --out ct_1200
"""

from __future__ import annotations

import argparse
import math

import numpy as np

from _common import out_path, plt, save_json, savefig

from lenssim.detector import Detector
from lenssim.spectrometer import CTDesign, Spectrometer, build_bundle

# CIE 1931 明视觉函数 V(lam)，10 nm 间隔（400-700 nm），用于 W/m2 -> lx
_V_WL = np.arange(400.0, 701.0, 10.0)
_V_LAM = np.array([
    0.0004, 0.0012, 0.0040, 0.0116, 0.0230, 0.0380, 0.0600, 0.0910,
    0.1390, 0.2080, 0.3230, 0.5030, 0.7100, 0.8620, 0.9540, 0.9950,
    0.9950, 0.9520, 0.8700, 0.7570, 0.6310, 0.5030, 0.3810, 0.2650,
    0.1750, 0.1070, 0.0610, 0.0320, 0.0170, 0.0082, 0.0041,
])


def planck_radiance(lam_nm, temp_k: float = 2856.0) -> np.ndarray:
    """普朗克光谱辐亮度 [W/(m2 sr nm)]（黑体，n=1）。"""
    h, c, kb = 6.62607015e-34, 2.99792458e8, 1.380649e-23
    lam = np.asarray(lam_nm, dtype=float) * 1e-9
    b_lam = 2.0 * h * c ** 2 / lam ** 5 / (np.exp(h * c / (lam * kb * temp_k)) - 1.0)
    return b_lam * 1e-9        # W/(m3 sr) -> W/(m2 sr nm)


def photopic_weight(lam_nm) -> np.ndarray:
    return np.interp(lam_nm, _V_WL, _V_LAM, left=0.0, right=0.0)


# ---------------------------------------------------------------------- 绘图
def _mirror_arc(el, n: int = 121) -> np.ndarray:
    R = abs(float(el.radius))
    half = min(float(el.semi_aperture) / R, 0.95)
    th = np.linspace(-math.asin(half), math.asin(half), n)
    loc = np.stack([R * np.sin(th), np.zeros(n), R * (1.0 - np.cos(th))], axis=1)
    return loc @ el.matrix.T + el.origin


def _local_segment(el, width: float, n: int = 2) -> np.ndarray:
    s = np.linspace(-0.5 * width, 0.5 * width, n)
    loc = np.stack([s, np.zeros(n), np.zeros(n)], axis=1)
    return loc @ el.matrix.T + el.origin


def draw_spectrometer(ax, sp: Spectrometer) -> None:
    d = sp.design
    for el in sp.elements:
        if el.name.startswith("M"):
            p = _mirror_arc(el)
        elif el.kind == "grating":
            p = _local_segment(el, d.grating_size_mm, 21)
        else:
            p = _local_segment(el, d.det_width_mm)
        col = {"grating": "#8e44ad", "detector": "#c0392b"}.get(el.kind, "#7f8c8d")
        ax.plot(p[:, 0], p[:, 2], color=col, lw=2.8, solid_capstyle="round", zorder=3)

    lab = {"M1": f"M1 (R={2 * d.f_mm:g})", "M2": f"M2 (R={2 * d.f_mm:g})",
           "GRATING": f"光栅 {d.groove_per_mm:g} g/mm", "DETECTOR": "焦面"}
    off = {"M1": (-6, 8), "M2": (6, 8), "GRATING": (0, -14), "DETECTOR": (0, -14)}
    for el in sp.elements:
        ax.annotate(lab.get(el.name, el.name), (el.origin[0], el.origin[2]),
                    textcoords="offset points", xytext=off.get(el.name, (0, 8)),
                    fontsize=8, ha="center", color="#2c3e50")
    s = sp.layout.slit
    ax.plot(s[0], s[2], "s", ms=5, color="#16a085", zorder=4)
    ax.annotate("狭缝", (s[0], s[2]), textcoords="offset points", xytext=(-4, -13),
                fontsize=8, ha="center", color="#16a085")
    ax.set_xlabel("x / mm  (色散方向)")
    ax.set_ylabel("z / mm  (光栅法线)")
    ax.set_aspect("equal", adjustable="datalim")
    ax.grid(alpha=0.25, lw=0.5)


def draw_rays(ax, sp: Spectrometer, n_wl: int = 7) -> None:
    """光栅之前与波长无关（画灰），之后按波长着色。"""
    d = sp.design
    tiny = build_bundle(d, sp.layout, n_slit=1, n_pupil=9, seed=11)
    pts = sp.paths(tiny, d.lambda_c_nm)
    for k in range(pts.shape[0]):
        ax.plot(pts[k, :3, 0], pts[k, :3, 2], color="#95a5a6", lw=0.6,
                alpha=0.75, zorder=2)
    cmap = plt.get_cmap("turbo")
    for lam in np.linspace(d.lam_min_nm, d.lam_max_nm, n_wl):
        pts = sp.paths(tiny, lam)
        c = cmap((lam - d.lam_min_nm) / max(d.lam_max_nm - d.lam_min_nm, 1e-9))
        for k in range(pts.shape[0]):
            ax.plot(pts[k, 2:, 0], pts[k, 2:, 2], color=c, lw=0.75,
                    alpha=0.85, zorder=2)
    sm = plt.cm.ScalarMappable(cmap=cmap,
                               norm=plt.Normalize(d.lam_min_nm, d.lam_max_nm))
    ax.figure.colorbar(sm, ax=ax, shrink=0.75, label="波长 / nm")


# ---------------------------------------------------------------------- 主流程
def main(argv=None) -> int:
    p = argparse.ArgumentParser(description="Czerny-Turner 光谱仪焦面辐照度仿真")
    p.add_argument("--spectrum", default="planck:2856", help="planck:2856 / mono:550")
    p.add_argument("--seed", type=int, default=2024)
    p.add_argument("--focal", type=float, default=100.0, help="球面镜焦距 mm")
    p.add_argument("--alpha", type=float, default=30.0, help="光栅入射角 deg")
    p.add_argument("--offaxis", type=float, default=12.0, help="镜面离轴角 deg")
    p.add_argument("--groove", type=float, default=600.0, help="刻线密度 /mm")
    p.add_argument("--diffraction-order", type=int, default=1, help="衍射级次 m")
    p.add_argument("--beam-radius", type=float, default=9.0, help="照明光束半径 mm")
    p.add_argument("--slit-width", type=float, default=0.02, help="狭缝宽度 mm")
    p.add_argument("--slit-height", type=float, default=4.0, help="狭缝高度 mm")
    p.add_argument("--n-wavelengths", type=int, default=121)
    p.add_argument("--slit-samples", type=int, default=60)
    p.add_argument("--pupil-samples", type=int, default=200)
    p.add_argument("--trace-order", choices=["sequential", "nearest"], default="sequential")
    p.add_argument("--bin", type=float, default=0.05, help="探测器分箱 mm")
    p.add_argument("--out", default="ct_spectrometer", help="results/ 子目录名")
    args = p.parse_args(argv)

    temp_k = 2856.0
    if args.spectrum.lower().startswith("planck:"):
        temp_k = float(args.spectrum.split(":", 1)[1])

    design = CTDesign(
        f_mm=args.focal, alpha_deg=args.alpha, offaxis_deg=args.offaxis,
        groove_per_mm=args.groove, order=args.diffraction_order,
        beam_radius_mm=args.beam_radius,
        slit_width_mm=args.slit_width, slit_height_mm=args.slit_height,
    )

    print(f"[1/6] 布局解算：f={design.f_mm:g} mm, {design.groove_per_mm:g} g/mm, "
          f"alpha={design.alpha_deg:g}°, m={design.order}")
    sp = Spectrometer(design, order="sequential")
    lay = sp.layout
    print(f"      beta_c = {lay.beta_c_deg:.3f}°   "
          f"|S-M1| = {np.linalg.norm(lay.slit - lay.m1):.3f} mm")
    for name in ("slit", "m1", "grating", "m2", "detector"):
        v = getattr(lay, name)
        print(f"      {name:9s} x={v[0]:+9.3f}  z={v[2]:+9.3f}")

    print("[2/6] 自动对焦（最小谱线宽度）")
    bun = build_bundle(design, lay, n_slit=args.slit_samples,
                       n_pupil=args.pupil_samples, seed=args.seed)
    af = sp.autofocus(bundle=bun)
    print(f"      d(M2→焦面) = {af['det_mm']:.3f} mm   "
          f"rms_u = {af['rms_u_mm'] * 1e3:.2f} um")

    print("[3/6] 逐面命中与色散标定")
    diag = sp.diagnose(bundle=bun)
    for s in diag["stages"]:
        print(f"      {s['element']:9s} {s['hit']:6d}/{s['of']:6d}")
    print(f"      M1 准直误差 max = {diag['collimation_max_deg']:.3f}°")

    wls = np.linspace(design.lam_min_nm, design.lam_max_nm, args.n_wavelengths)
    d_lam = float(wls[1] - wls[0]) if wls.size > 1 else 1.0
    disp = sp.dispersion(wls, bundle=build_bundle(
        design, lay, n_slit=12, n_pupil=80, seed=args.seed + 5))
    nm_per_mm = float(disp["nm_per_mm"])
    print(f"      线性色散 = {nm_per_mm:.4f} nm/mm  (R^2 = {disp['r2']:.6f})")

    # 反向追迹自检：从焦面主光点退回，应当落回狭缝
    rec = []
    for lam in (design.lam_min_nm, design.lambda_c_nm, design.lam_max_nm):
        row = min(disp["rows"], key=lambda r: abs(r["lambda_nm"] - lam))
        rec.append(sp.reciprocity(row["lambda_nm"], row["u_mm"]))
    print("      反向追迹回到狭缝：" + "  ".join(
        f"{r['lambda_nm']:.0f}nm→{r['max_error_mm'] * 1e3:.2f}um" for r in rec))

    print(f"[4/6] 辐射度量追迹：{temp_k:g} K，{args.n_wavelengths} 个波长 × "
          f"{len(bun)} 条光线 = {args.n_wavelengths * len(bun) / 1e6:.2f} M")
    sp.system.order = args.trace_order
    radiance = planck_radiance(wls, temp_k)          # W/(m2 sr nm)

    half_w = 0.5 * design.det_width_mm + 1.0
    det = Detector(x_limits=(-half_w, half_w),
                   y_limits=(-0.5 * design.det_height_mm, 0.5 * design.det_height_mm),
                   bin_size=args.bin)
    edges_u = np.arange(-half_w, half_w + 1e-9, args.bin)
    prof_u = np.zeros(edges_u.size - 1)              # dP/du，W/mm

    # 每条光线的波长在它所属的 dλ 元内随机 —— 否则离散采样会把连续谱画成梳状
    rng = np.random.default_rng(args.seed + 1)
    p_lam = np.zeros(wls.size)
    n_hit = np.zeros(wls.size, dtype=int)
    for i, (lam, l_lam) in enumerate(zip(wls, radiance)):
        wls_ray = lam + (rng.random(len(bun)) - 0.5) * d_lam
        res = sp.trace(bun, wls_ray, weights=l_lam * d_lam)
        hit = res.element == sp.det_index
        n_hit[i] = int(hit.sum())
        if not np.any(hit):
            continue
        u, v, w = res.uv[hit, 0], res.uv[hit, 1], res.weights[hit]
        det.accumulate(u, v, w)
        prof_u += np.histogram(u, bins=edges_u, weights=w)[0]
        p_lam[i] = float(w.sum())

    dp_dlam = p_lam / d_lam                          # W/nm
    disp_rows = disp["rows"]
    u_arr = np.array([r["u_mm"] for r in disp_rows])
    rms_arr = np.array([r["rms_u_mm"] for r in disp_rows])
    fwhm_nm = 2.3548 * rms_arr * abs(nm_per_mm)
    i_c = int(np.argmin(np.abs(wls - design.lambda_c_nm)))
    fwhm_c = float(fwhm_nm[i_c])

    e_map = det.irradiance()                          # 波段积分，W/m2
    p_in = float(bun.geo.sum()) * d_lam * float(radiance.sum())
    p_det = float(p_lam.sum())
    tau = p_det / p_in if p_in > 0 else float("nan")
    tau_ideal = design.mirror_reflectance ** 2 * design.grating_efficiency

    # 每个像元几乎单色 -> 局部光谱辐照度 E_lam = E_map / (bin*nm_per_mm)
    lam_px = float(disp["intercept_nm"]) + nm_per_mm * det.centers_x[None, :]
    lam_px = np.broadcast_to(lam_px, e_map.shape)
    e_lam_px = e_map / (args.bin * abs(nm_per_mm))    # W/(m2 nm)
    e_v_map = 683.0 * e_map * photopic_weight(lam_px)  # lx
    e_v_peak = float(np.nanmax(e_v_map))

    print(f"      入射功率 = {p_in * 1e3:.4f} mW   焦面功率 = {p_det * 1e3:.4f} mW   "
          f"tau = {tau:.4f} (理想 {tau_ideal:.4f})")
    print(f"      峰值辐照度 = {np.nanmax(e_map):.4e} W/m2  "
          f"= {np.nanmax(e_lam_px):.4e} W/(m2 nm)  ≈ {e_v_peak:.4e} lx")
    print(f"      谱线 FWHM 中位 {np.nanmedian(fwhm_nm):.3f} nm，"
          f"最差 {np.nanmax(fwhm_nm):.3f} nm")

    print("[5/6] 出图")
    fig, ax = plt.subplots(figsize=(8.4, 7.0))
    draw_spectrometer(ax, sp)
    draw_rays(ax, sp)
    ax.set_title(f"Czerny-Turner 布局 f={design.f_mm:g} mm, "
                 f"{design.groove_per_mm:g} g/mm, 离轴 {design.offaxis_deg:g}°")
    savefig(fig, f"{args.out}/ct_layout.png")

    fig, axes = plt.subplots(1, 2, figsize=(11.0, 4.0),
                             gridspec_kw={"width_ratios": [1.25, 1.0]})
    im = axes[0].imshow(e_map, origin="lower", aspect="auto",
                        extent=[det.edges_x[0], det.edges_x[-1],
                                det.edges_y[0], det.edges_y[-1]],
                        cmap="inferno")
    axes[0].set_xlabel("u / mm  (色散)")
    axes[0].set_ylabel("v / mm  (狭缝高度)")
    axes[0].set_title(f"焦面辐照度 W/m2（{temp_k:g} K 积分）")
    fig.colorbar(im, ax=axes[0], fraction=0.046)

    uc = 0.5 * (edges_u[:-1] + edges_u[1:])
    axes[1].plot(uc, prof_u / args.bin * 1e3, color="#c0392b", lw=1.5)
    axes[1].set_xlabel("u / mm")
    axes[1].set_ylabel("dP/du  /  mW mm-1")
    axes[1].set_title("谱线（沿色散方向积分）")
    axes[1].grid(alpha=0.3, lw=0.5)
    ax2 = axes[1].twiny()
    xl = axes[1].get_xlim()
    ax2.set_xlim((float(disp["intercept_nm"]) + nm_per_mm * xl[0],
                  float(disp["intercept_nm"]) + nm_per_mm * xl[1]))
    ax2.set_xlabel("λ / nm")
    savefig(fig, f"{args.out}/ct_focal_irradiance.png")

    fig, axes = plt.subplots(1, 3, figsize=(12.6, 3.6))
    axes[0].plot(wls, radiance / np.nanmax(radiance), color="#7f8c8d", lw=2.4,
                 ls="--", label=f"{temp_k:g} K 黑体")
    axes[0].plot(wls, dp_dlam / np.nanmax(dp_dlam), color="#c0392b", lw=1.2,
                 label="焦面 dP/dλ")
    axes[0].set_xlabel("λ / nm")
    axes[0].set_ylabel("归一化")
    axes[0].set_title("光谱响应（两条曲线重合）")
    axes[0].legend(fontsize=7)
    axes[0].grid(alpha=0.3, lw=0.5)

    axes[1].plot(wls, fwhm_nm, "-", color="#2980b9", lw=1.4)
    axes[1].axhline(design.slit_width_mm * abs(nm_per_mm), ls="--", lw=1.0,
                    color="#e67e22", label="狭缝几何极限")
    axes[1].set_xlabel("λ / nm")
    axes[1].set_ylabel("谱线 FWHM / nm")
    axes[1].set_title("光谱分辨率（等效高斯）")
    axes[1].legend(fontsize=7)
    axes[1].grid(alpha=0.3, lw=0.5)

    resid = (u_arr - (wls - float(disp["intercept_nm"])) / nm_per_mm) * abs(nm_per_mm)
    axes[2].plot(wls, resid, "-", color="#27ae60", lw=1.4)
    axes[2].set_xlabel("λ / nm")
    axes[2].set_ylabel("波长标定残差 / nm")
    axes[2].set_title(f"线性色散 {nm_per_mm:.2f} nm/mm")
    axes[2].grid(alpha=0.3, lw=0.5)
    savefig(fig, f"{args.out}/ct_spectrum.png")

    print("[6/6] 写数据")
    np.savez(out_path(f"{args.out}/ct_focal_plane.npz"),
             edges_x=det.edges_x, edges_y=det.edges_y,
             irradiance_W_per_m2=e_map, counts=det.counts,
             spectral_irradiance_W_per_m2_nm=e_lam_px,
             illuminance_lx=e_v_map,
             edges_u=edges_u, dPdu_W_per_mm=prof_u / args.bin,
             wavelength_nm=wls, dP_dlam_W_per_nm=dp_dlam,
             u_mm=u_arr, fwhm_nm=fwhm_nm, n_hit=n_hit)

    csv = out_path(f"{args.out}/ct_spectrum.csv")
    with open(csv, "w", encoding="utf-8") as fh:
        fh.write("lambda_nm,u_mm,fwhm_nm,dP_dlam_W_per_nm,n_hit\n")
        for i, lam in enumerate(wls):
            fh.write(f"{lam:.3f},{u_arr[i]:.6f},{fwhm_nm[i]:.5f},"
                     f"{dp_dlam[i]:.6e},{n_hit[i]}\n")

    summary = {
        "design": sp.summary(),
        "source": {"model": f"黑体 {temp_k:g} K（普朗克光谱辐亮度）",
                   "radiance_peak_W_per_m2_sr_nm": float(np.max(radiance)),
                   "band_nm": [float(wls[0]), float(wls[-1])],
                   "d_lambda_nm": d_lam},
        "radiometry": {
            "power_in_W": p_in, "power_on_detector_W": p_det,
            "throughput": tau, "throughput_ideal": tau_ideal,
            "peak_irradiance_W_per_m2": float(np.nanmax(e_map)),
            "peak_spectral_irradiance_W_per_m2_nm": float(np.nanmax(e_lam_px)),
            "peak_illuminance_lx": e_v_peak,
            "lit_area_mm2": float(det.bin_area * (det.counts > 0).sum()),
        },
        "geometry": {"f_mm": design.f_mm,
                     "f_number": design.f_mm / (2 * design.beam_radius_mm),
                     "beam_radius_mm": design.beam_radius_mm,
                     "solid_angle_sr": bun.solid_angle_sr,
                     "etendue_m2_sr": bun.area_mm2 * 1e-6 * bun.solid_angle_sr},
        "imaging": {"nm_per_mm": nm_per_mm, "dispersion_r2": disp["r2"],
                    "fwhm_nm_median": float(np.nanmedian(fwhm_nm)),
                    "fwhm_nm_max": float(np.nanmax(fwhm_nm)),
                    "fwhm_nm_center": fwhm_c,
                    "resolving_power_center": float(design.lambda_c_nm / fwhm_c),
                    "detector_distance_mm": af["det_mm"],
                    "autofocus_rms_u_um": af["rms_u_mm"] * 1e3},
        "diagnostics": {"elements": diag["stages"],
                        "collimation_max_deg": diag["collimation_max_deg"],
                        "reciprocity": rec,
                        "trace_order": args.trace_order,
                        "rays_per_wavelength": len(bun),
                        "total_rays": int(args.n_wavelengths * len(bun))},
    }
    save_json(f"{args.out}/summary.json", summary)

    md = out_path(f"{args.out}/summary.md")
    rec_txt = ", ".join(
        "{:.0f}nm: {:.1f} µm".format(r["lambda_nm"], r["max_error_mm"] * 1e3)
        for r in rec)
    with open(md, "w", encoding="utf-8") as fh:
        fh.write(f"""# Czerny-Turner 光谱仪 — {temp_k:g} K 焦面照度仿真

## 结构
| 项目 | 值 |
|---|---|
| 焦距（两镜相同） | {design.f_mm:g} mm（f/{design.f_mm / (2 * design.beam_radius_mm):.1f}，光束半径 {design.beam_radius_mm:g} mm） |
| 光栅 | {design.groove_per_mm:g} g/mm，m={design.order}，入射角 {design.alpha_deg:g}° |
| 中心波长 | {design.lambda_c_nm:g} nm（β = {lay.beta_c_deg:.3f}°） |
| 镜面离轴角 | {design.offaxis_deg:g}°（主光线与镜面法线夹角） |
| 狭缝 | {design.slit_width_mm * 1e3:g} µm × {design.slit_height_mm:g} mm |
| 工作波段 | {design.lam_min_nm:g}–{design.lam_max_nm:g} nm |
| 追迹方式 | {args.trace_order}（{args.n_wavelengths} λ × {len(bun)} 光线） |

## 关键点坐标（xz 平面，mm）
| 元件 | x | z |
|---|---|---|
| 狭缝 | {lay.slit[0]:+.3f} | {lay.slit[2]:+.3f} |
| M1 | {lay.m1[0]:+.3f} | {lay.m1[2]:+.3f} |
| 光栅 | {lay.grating[0]:+.3f} | {lay.grating[2]:+.3f} |
| M2 | {lay.m2[0]:+.3f} | {lay.m2[2]:+.3f} |
| 焦面 | {lay.detector[0]:+.3f} | {lay.detector[2]:+.3f} |

## 成像
| 项目 | 值 |
|---|---|
| 线性色散 | {nm_per_mm:.3f} nm/mm（R² = {disp["r2"]:.6f}） |
| 谱线 FWHM | 中心 {fwhm_c:.3f} nm，全波段中位 {np.nanmedian(fwhm_nm):.3f} nm，最差 {np.nanmax(fwhm_nm):.3f} nm |
| 分辨本领（中心 {design.lambda_c_nm:g} nm） | R = λ/Δλ ≈ {design.lambda_c_nm / fwhm_c:.0f} |
| 焦面距离 | {af["det_mm"]:.3f} mm（自动对焦，rms_u = {af["rms_u_mm"] * 1e3:.1f} µm） |
| 通光命中 | {' / '.join(f"{s['element']}={s['hit']}/{s['of']}" for s in diag["stages"])} |
| M1 准直误差 | {diag["collimation_max_deg"]:.3f}° |
| 反向追迹回狭缝 | {rec_txt} |

## 辐射度量
| 项目 | 值 |
|---|---|
| 狭缝处光谱辐亮度 | 峰值 {np.max(radiance):.4e} W/(m²·sr·nm) |
| 接收立体角 / 集光率 | {bun.solid_angle_sr * 1e3:.2f} msr / {bun.area_mm2 * 1e-6 * bun.solid_angle_sr:.4e} m²·sr |
| 入射光功率 | {p_in * 1e3:.4f} mW |
| 焦面总功率 | {p_det * 1e3:.4f} mW |
| 透过率 | {tau:.4f}（镜面 0.95×2 × 光栅 0.75 = {tau_ideal:.4f}） |
| 峰值辐照度 | {np.nanmax(e_map):.4e} W/m² |
| 峰值光谱辐照度 | {np.nanmax(e_lam_px):.4e} W/(m²·nm) |
| 峰值照度 | {e_v_peak:.4e} lx |

口径全部容得下全波段谱线横移，因此透过率等于镀膜/衍射效率之积（无渐晕）。
""")
    print(f"  报告已保存: results/{args.out}/summary.md")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())