"""解析自检：只用解析解验证自研 tracer / 采样 / 分箱 / 衍射 FFT 的正确性。

覆盖：
  1. 平面折射的 Snell 定律与光程累加
  2. 单个球面折射的近轴焦点（s' = n'R/(n'-n)）
  3. 理想圆孔的 Airy 斑（首暗环半径、首环内圈入能量 83.8%）
  4. 朗伯面光源经过圆形光阑的总功率 P = L*A*pi*sin^2(theta)（验证权重与分箱定标）

运行：conda run -n lenssim python scripts/00_selftest.py
"""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from lenssim import glass  # noqa: E402
from lenssim.detector import Detector  # noqa: E402
from lenssim.diffraction import encircled_energy_psf, psf_from_opd  # noqa: E402
from lenssim.sources import LambertianSource  # noqa: E402
from lenssim.system import LensSystem, Surface  # noqa: E402
from lenssim.tracer import trace  # noqa: E402

RESULTS: list[tuple[str, bool, str]] = []


def check(name: str, ok: bool, detail: str) -> None:
    RESULTS.append((name, bool(ok), detail))
    print(f"[{'PASS' if ok else 'FAIL'}] {name}: {detail}")


# ---------------------------------------------------------------------- 1. Snell
def test_snell() -> None:
    sysm = LensSystem(
        [
            Surface(radius=None, thickness=10.0, glass="N-BK7", semi_aperture=50.0),
            Surface(radius=None, thickness=0.0, glass="air", is_image=True),
        ],
        name="平面折射",
    )
    theta1 = np.deg2rad(30.0)
    origin = np.array([[0.0, 0.0, -1.0]])
    d = np.array([[np.sin(theta1), 0.0, np.cos(theta1)]])
    res = trace(sysm, origin, d, 550.0)

    n2 = float(glass.index("N-BK7", 550.0))
    theta2_expect = np.arcsin(np.sin(theta1) / n2)
    theta2_meas = np.arctan2(res.directions[0, 0], res.directions[0, 2])
    err = abs(theta2_meas - theta2_expect)

    d1 = 1.0 / np.cos(theta1)
    d2 = 10.0 / np.cos(theta2_meas)
    opl_expect = d1 + n2 * d2
    check(
        "平面折射 Snell + 光程",
        err < 1e-12 and abs(res.opl[0] - opl_expect) < 1e-9,
        f"折射角误差 {np.rad2deg(err):.2e} deg, 光程 {res.opl[0]:.9f} vs {opl_expect:.9f} mm",
    )


# ---------------------------------------------------------------------- 2. 球面折射
def test_spherical_focus() -> None:
    R = 50.0
    n = float(glass.index("N-BK7", 550.0))
    sysm = LensSystem(
        [
            Surface(radius=R, thickness=400.0, glass="N-BK7", semi_aperture=10.0),
            Surface(radius=None, thickness=0.0, glass="air", is_image=True),
        ],
        name="单球面",
    )
    s_parax = n * R / (n - 1.0)
    s_ray = sysm.bfd(550.0)

    # 近轴平行光线（h=0.5 mm）的真实轴向交点
    origin = np.array([[0.0, 0.5, -1e4]])
    res = trace(sysm, origin, np.array([[0.0, 0.0, 1.0]]), 550.0)
    hit_y, hit_z = res.hit[0, 1], res.hit[0, 2]
    dy, dz = res.directions[0, 1], res.directions[0, 2]
    z_cross = hit_z + (-hit_y / dy) * dz

    check(
        "单球面近轴焦点",
        abs(s_ray - s_parax) < 1e-9 and abs(z_cross - s_parax) < 0.05,
        f"近轴解析 {s_parax:.6f} mm, 近轴追迹 {s_ray:.6f} mm, 真实光线(h=0.5mm) 交点 {z_cross:.4f} mm",
    )


# ---------------------------------------------------------------------- 3. Airy
def test_airy() -> None:
    wl_nm, z_ref, r_pup, n_pix = 550.0, 60.0, 5.0, 128
    lin = np.linspace(-r_pup, r_pup, n_pix)
    U, V = np.meshgrid(lin, lin)
    mask = (U * U + V * V) <= r_pup ** 2
    opd = np.zeros_like(U)

    out = psf_from_opd(U, V, opd, mask, wl_nm, z_ref, pupil_scale=1.0, pad=8)

    na = r_pup / z_ref
    r_expect = 0.61 * wl_nm * 1e-3 / na  # um
    # 用"圈入能量 83.8% 对应的半径"作为首暗环半径的等效判据（对离散采样更稳健）
    radii, ee = encircled_energy_psf(out["psf"], out["dx_um"])
    r_838 = float(np.interp(0.838, ee, radii))
    ee_first = float(np.interp(r_expect, radii, ee))

    check(
        "理想圆孔 Airy 斑",
        abs(r_838 - r_expect) / r_expect < 0.04 and abs(ee_first - 0.838) < 0.02,
        f"83.8% 圈入半径 {r_838:.3f} um vs 理论首暗环 {r_expect:.3f} um（偏差 {(r_838 / r_expect - 1) * 100:+.1f}%）；"
        f"理论首暗环处的圈入能量 {ee_first * 100:.1f}% (理论 83.8%)；Strehl={out['strehl']:.4f}",
    )


# ---------------------------------------------------------------------- 4. 朗伯定标
def test_lambertian_power() -> None:
    a, d_src, d_det = 5.0, 300.0, 100.0
    sysm = LensSystem(
        [
            Surface(radius=None, thickness=d_det, glass="air", semi_aperture=a, is_stop=True),
            Surface(radius=None, thickness=0.0, glass="air", is_image=True),
        ],
        name="圆形光阑",
    )
    L, size = 1.0, 20.0
    src = LambertianSource(plane_z=-d_src, radiance=L, shape="rect", size=(size, size))
    z_ep, r_ep = sysm.entrance_pupil(550.0, d_src)
    rng = np.random.default_rng(7)
    n = 2_000_000
    origin, dirs, w = src.sample(n, z_ep, r_ep, rng)
    res = trace(sysm, origin, dirs, 550.0)

    det = Detector(x_limits=(-15.0, 15.0), y_limits=(-15.0, 15.0), bin_size=0.05)
    det.accumulate(res.hit[res.alive, 0], res.hit[res.alive, 1], w[res.alive])

    p_meas = det.total_power()
    sin_th = a / np.hypot(a, d_src)
    p_expect = L * src.area * np.pi * sin_th ** 2
    rel = abs(p_meas / p_expect - 1.0)

    check(
        "朗伯面光源总功率定标",
        rel < 0.01,
        f"实测 {p_meas:.6e} W vs 理论 {p_expect:.6e} W，相对偏差 {rel * 100:.2f}%",
    )


def test_cone_source_calibration() -> None:
    """窄发散角光源的权重定标：E = pi*L*sin^2(min(发光锥, 孔径角))。

    光阑半径 5 mm 在 z=0，源在 z=-300，探测器在 z=+100：
      * 发光 NA=0.01（半角 0.573°）< 孔径角(从像面看 2.86°) -> 由发光锥决定
      * 发光 NA=0.05（半角 2.86°）-> 由孔径角决定
    """
    a, d_src, d_det = 5.0, 300.0, 100.0
    sysm = LensSystem(
        [
            Surface(radius=None, thickness=d_det, glass="air", semi_aperture=a, is_stop=True),
            Surface(radius=None, thickness=0.0, glass="air", is_image=True),
        ],
        name="圆形光阑（窄角度源）",
    )
    L, size, n = 1.0, 60.0, 12_000_000
    z_ep, r_ep = sysm.entrance_pupil(550.0, d_src)
    u_ap = np.arcsin((a / np.hypot(a, d_det)))  # 孔径从像面看的半角
    r_sel = 0.5  # 取中心圆域（用圆而不是方框，面积才和解析式的"全锥"对应）

    for na_src in (0.01, 0.05):
        src = LambertianSource(plane_z=-d_src, radiance=L, shape="rect", size=(size, size),
                               emission_na=na_src)
        rng = np.random.default_rng(11)
        origin, dirs, w = src.sample(n, z_ep, r_ep, rng)
        res = trace(sysm, origin, dirs, 550.0)
        alive = res.alive
        r_hit = np.hypot(res.hit[:, 0], res.hit[:, 1])
        m = alive & (r_hit < r_sel)
        e_meas = float(w[m].sum()) / (np.pi * r_sel ** 2) * 1e6  # W/m^2
        u_src = float(np.arcsin(na_src))
        u_eff = min(u_src, u_ap)
        e_expect = np.pi * L * np.sin(u_eff) ** 2
        rel = abs(e_meas / e_expect - 1.0)
        check(
            f"窄发散角源定标 NA={na_src}",
            rel < 0.03,
            f"实测 {e_meas:.4e} vs 理论 {e_expect:.4e} W/m²（偏差 {rel * 100:+.1f}%，"
            f"限制方={'发光锥' if u_src < u_ap else '孔径'}，{int(m.sum())} 条光线）",
        )


def test_detector_binning() -> None:
    """探测器分箱语义：越界光线必须丢弃（不能 clip 到边缘像元），且与 histogram2d 逐位一致。"""
    from lenssim.detector import Detector

    d = Detector(x_limits=(-2, 2), y_limits=(-2, 2), bin_size=1.0)
    d.accumulate(np.array([0.5, 100.0, -100.0, 0.5]),
                 np.array([0.5, 0.0, 0.0, 0.5]),
                 np.array([1.0, 5.0, 5.0, 2.0]))
    ok_drop = abs(d.power.sum() - 3.0) < 1e-12 and d.counts.sum() == 2

    rng = np.random.default_rng(3)
    worst = 0.0
    for xl, yl, b in (((-5, 5), (-3, 3), 0.7), ((-18, 18), (-12, 12), 0.05)):
        dd = Detector(x_limits=xl, y_limits=yl, bin_size=b)
        x = rng.uniform(xl[0] * 1.3, xl[1] * 1.3, 40000)
        y = rng.uniform(yl[0] * 1.3, yl[1] * 1.3, 40000)
        wt = rng.random(40000)
        dd.accumulate(x, y, wt)
        ref, _, _ = np.histogram2d(y, x, bins=[dd.edges_y, dd.edges_x], weights=wt)
        worst = max(worst, float(np.abs(dd.power - ref).max()))
    check("探测器分箱（越界丢弃 + 与 histogram2d 一致）", ok_drop and worst == 0.0,
          f"越界丢弃={'OK' if ok_drop else '失败'}；与 histogram2d 最大差 {worst:.1e}")


def main() -> int:
    print("=" * 78)
    print("lenssim 解析自检")
    print("=" * 78)
    test_snell()
    test_spherical_focus()
    test_airy()
    test_lambertian_power()
    test_cone_source_calibration()
    test_detector_binning()
    n_fail = sum(1 for _, ok, _ in RESULTS if not ok)
    print("-" * 78)
    print(f"共 {len(RESULTS)} 项，通过 {len(RESULTS) - n_fail} 项，失败 {n_fail} 项")
    return 0 if n_fail == 0 else 1


if __name__ == "__main__":
    raise SystemExit(main())