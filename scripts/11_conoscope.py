"""锥光（conoscopic / Fourier）用法验证：拿公开广角处方当锥光镜，测"角度→半径"映射。

等价性说明（很重要）：锥光镜把**物方角度**映射成**像面半径**。无论是"物在前焦面、发散角 θ"
还是"物在无穷远、入射角 θ"，进镜头后的都是同一束平行光 → 像面落点相同。所以用
**平行光束**测 y'(θ) 就是锥光标定曲线，且不需要前焦面（微型镜头 f≈0.66 mm 时前焦面求根
不稳定，本脚本刻意绕开）。

理想锥光镜要满足正弦条件 y' = f·sinθ（半径 ∝ NA = sinθ）；普通成像镜头是 f·tanθ。
偏差就是"能不能直接当锥光镜用"的量化指标。

用法：python scripts/11_conoscope.py [--lens wide_angle_100fov] [--rays 1.5e6]
产物：results/conoscope_<lens>.{png,json}
"""

from __future__ import annotations

import argparse
import json
import sys
import warnings
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "scripts"))
warnings.filterwarnings("ignore")

from _common import plt, savefig  # noqa: E402

from lenssim.detector import Detector  # noqa: E402
from lenssim.simulate import run_monte_carlo  # noqa: E402
from lenssim.sources import LambertianSource  # noqa: E402
from lenssim.spectrum import Spectrum  # noqa: E402
from lenssim.system import LensSystem  # noqa: E402
from lenssim.tracer import trace  # noqa: E402

WL = 550.0
FAR = 1.0e7


def main() -> int:
    ap = argparse.ArgumentParser(description="锥光/Fourier 用法验证（角度→半径映射）")
    ap.add_argument("--lens", default="wide_angle_100fov")
    ap.add_argument("--rays", type=float, default=1.5e6)
    args = ap.parse_args()

    path = ROOT / "data" / "lenses" / f"{args.lens}.json"
    meta = json.loads(path.read_text(encoding="utf-8"))["meta"]
    system = LensSystem.from_json(path)
    f = float(meta["reference_efl_mm"])
    theta_max = float(max(meta["fields"]))
    z_img = float(system.z[-1])
    print(f"镜头 {args.lens}: f={f:.4f} mm, 像面 z={z_img:.4f}, 设计最大视场 {theta_max:.0f}°")

    # ---------------- 1) 平行光束扫角 → 像面落点 y'(θ) ----------------
    th = np.linspace(0.0, theta_max, 26)
    z_ep, r_ep = system.entrance_pupil(WL, FAR)
    dirs = np.stack([np.zeros_like(th), -np.sin(np.deg2rad(th)), np.cos(np.deg2rad(th))], axis=1)
    # 主光线 = 瞄准入瞳中心的那条：从入瞳中心沿 -dir 退回 FAR
    org = np.stack([np.zeros_like(th), np.zeros_like(th), np.full_like(th, z_ep)], axis=1) - FAR * dirs
    res = trace(system, org, dirs, WL)
    ok = res.alive
    y_meas = np.where(ok, np.abs(res.hit[:, 1]), np.nan)      # 未通过的光线不参与统计
    y_sin, y_tan = f * np.sin(np.deg2rad(th)), f * np.tan(np.deg2rad(th))
    with np.errstate(invalid="ignore", divide="ignore"):
        dev = np.where(th > 0.5, (y_meas / y_sin - 1.0) * 100.0, np.nan)
    idx_ok = np.where(np.isfinite(y_meas))[0]
    k_last = int(idx_ok[-1]) if idx_ok.size else 0
    print(f"  主光线 {int(ok.sum())}/{th.size} 通过（最大通过角 {th[k_last]:.1f}°）；"
          f"相对 f·sinθ 偏差 {np.nanmin(dev):+.2f} … {np.nanmax(dev):+.2f} %")
    with np.errstate(invalid="ignore", divide="ignore"):
        dev_tan = (y_meas / y_tan - 1.0) * 100.0
    print(f"  同样这些点相对 f·tanθ 的偏差 {np.nanmin(dev_tan):+.2f} … {np.nanmax(dev_tan):+.2f} %"
          f"  → 更接近 {'sinθ（锥光特性）' if np.nanmax(np.abs(dev)) < np.nanmax(np.abs(dev_tan)) else 'tanθ（普通成像）'}")

    # ---------------- 2) 远处朗伯盘 → 后焦面照度（锥光"看一个漫射源"） ----------------
    y_max = float(np.nanmax(y_meas)) * 1.1
    det = Detector(x_limits=(-y_max, y_max), y_limits=(-y_max, y_max),
                   bin_size=max(2 * y_max / 300.0, 1e-3))
    d_src = 100.0 * f                      # 100f ≈ 无穷远（误差 O(f/d)=1%）
    r_src = d_src * np.tan(np.deg2rad(theta_max)) * 1.05
    src = LambertianSource(plane_z=-d_src, radiance=1.0, shape="disc", diameter=2 * r_src)
    mc = run_monte_carlo(system, src, Spectrum.parse("mono:550"), det, int(args.rays),
                         np.random.default_rng(2024), object_distance=d_src, wl_ref=WL,
                         chunk=500_000, engine="numba")
    E = det.irradiance()
    xs, ys = det.centers_x, det.centers_y
    X, Y = np.meshgrid(xs, ys)
    R = np.hypot(X, Y)
    edges = np.linspace(0, y_max, 56)
    idx = np.clip(np.digitize(R.ravel(), edges) - 1, 0, edges.size - 2)
    Er = np.array([np.nanmean(E.ravel()[idx == k]) if np.any(idx == k) else np.nan
                   for k in range(edges.size - 1)])
    sin_th = 0.5 * (edges[:-1] + edges[1:]) / f     # r ≈ f·sinθ 反推角度
    E_n = Er / np.nanmax(Er)
    print(f"  照度: 中心 {E[np.hypot(X, Y) < 0.05 * y_max].mean():.4e} W/m², "
          f"落到探测器 {100 * mc.power_detector / mc.power_sampled:.1f}% 抽样功率")

    # ---------------- 图 ----------------
    fig, axes = plt.subplots(1, 3, figsize=(15, 4.2), layout="constrained")
    ax = axes[0]
    ax.plot(th, y_meas, "o-", ms=4, label="实测 y′(θ)")
    ax.plot(th, y_sin, "--", label=r"$f\sin\theta$（正弦条件 → 锥光）")
    ax.plot(th, y_tan, ":", label=r"$f\tan\theta$（普通成像）")
    ax.set_xlabel("物方角度 θ (°)")
    ax.set_ylabel("像面半径 y′ (mm)")
    ax.set_title(f"角度→半径映射：{args.lens}", fontsize=9)
    ax.grid(alpha=0.3)
    ax.legend(fontsize=7)

    ax = axes[1]
    ax.plot(th, dev, "o-", ms=4, color="C3")
    ax.axhline(0, color="k", lw=0.8)
    ax.set_xlabel("物方角度 θ (°)")
    ax.set_ylabel(r"相对 $f\sin\theta$ 的偏差 (%)")
    ax.set_title("正弦条件偏差（0 = 理想锥光镜）", fontsize=9)
    ax.grid(alpha=0.3)

    ax = axes[2]
    im = ax.imshow(E, origin="lower", extent=[xs[0], xs[-1], ys[0], ys[-1]], cmap="inferno",
                   vmin=0, vmax=np.nanpercentile(E, 99.5))
    ax.set_xlabel("x (mm)")
    ax.set_ylabel("y (mm)")
    ax.set_title(f"后焦面照度（{d_src:.1f} mm 处朗伯盘，L=1）", fontsize=9)
    fig.colorbar(im, ax=ax, fraction=0.046, label="W/m²")

    out = f"conoscope_{args.lens}"
    savefig(fig, out + ".png")
    # 锥光传输曲线单独一张（横轴 sinθ，更好看）
    fig2, ax2 = plt.subplots(figsize=(5.2, 3.8))
    ax2.plot(sin_th, E_n, "o-", ms=3, label="实测 E/E_max")
    ax2.plot(sin_th, np.cos(np.arcsin(np.clip(sin_th, 0, 1))) ** 4, "--", lw=1,
             label=r"$\cos^4\theta$（参考）")
    ax2.set_xlabel(r"$\sin\theta\;(\approx r/f)$")
    ax2.set_ylabel("归一化照度")
    ax2.set_title(f"锥光传输曲线：{args.lens}", fontsize=9)
    ax2.grid(alpha=0.3)
    ax2.legend(fontsize=7)
    savefig(fig2, out + "_transfer.png")

    (ROOT / "results" / (out + ".json")).write_text(json.dumps({
        "lens": args.lens, "f_mm": f, "image_plane_z_mm": z_img,
        "theta_max_deg": theta_max, "source_distance_mm": d_src,
        "mapping": {"theta_deg": th.tolist(), "y_meas_mm": y_meas.tolist(),
                    "y_f_sin_mm": y_sin.tolist(), "y_f_tan_mm": y_tan.tolist(),
                    "dev_from_sine_pct": dev.tolist(),
                    "dev_from_tangent_pct_at_max": float(
                        (y_meas[-1] / max(y_tan[-1], 1e-12) - 1) * 100)},
        "transfer": {"sin_theta": sin_th.tolist(), "E_norm": E_n.tolist(),
                     "E_center_W_per_m2": float(np.nanmax(Er))},
        "note": "y'(θ) 用平行光束测得，与物在前焦面等价；微型镜头的前焦点见 README 已知限制",
    }, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"→ results/{out}.png / _transfer.png / .json")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())