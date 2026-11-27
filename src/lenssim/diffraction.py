"""衍射 PSF（按需开启）：光线光程 OPD -> 光瞳函数 -> FFT -> 点扩散函数。

流程
----
1. 在孔径光阑平面上取笛卡尔网格，用"瞄准迭代"让每条光线精确穿过网格点；
2. 追迹到像面，记录光程 OPL，扣除最小二乘平面（piston + tilt）得到波像差 OPD；
3. 光瞳函数 P = A(u,v) exp(-i 2*pi*OPD/lambda)，PSF = |FFT2(P)|^2；
4. 用同一光瞳的理想波前（OPD=0）作参考，给出 Strehl 与 Airy 对比。

近似说明：网格取在光阑平面，再按近轴关系线性映射到出瞳平面；NA=0.1 量级下
该近轴映射误差小于 1%（见 README 的局限说明）。
"""

from __future__ import annotations

import numpy as np

from . import analysis
from .system import LensSystem
from .tracer import trace


def sample_pupil_grid(
    system: LensSystem,
    wl_nm: float,
    object_distance: float,
    object_height: float = 0.0,
    n_pupil: int = 96,
    clamp: float = 0.98,
    iters: int = 30,
    tol: float = 1e-8,
) -> dict:
    """在孔径光阑平面上取网格，迭代修正方向使每条光线穿过网格点，返回网格坐标与 OPL。"""
    si = system.stop_index
    z_pup = float(system.z[si])
    r_target = float(system.surfaces[si].semi_aperture) * clamp
    lin = np.linspace(-r_target, r_target, n_pupil)
    U, V = np.meshgrid(lin, lin)
    mask = (U * U + V * V) <= r_target * r_target

    target = np.stack([U[mask], V[mask], np.full(mask.sum(), z_pup)], axis=1)
    origin = np.tile([0.0, object_height, -float(object_distance)], (target.shape[0], 1))

    # 矄准：从物点直接指向光阑面上的网格点会因前组折射而偏离，
    # 这里用"数值雅可比 + Newton" 把落点打到目标上（雅可比近似为常量，
    # 所以只需求一次，之后几步就能收敛到 1e-9 mm）。
    delta = 0.05  # mm，有限差分步长

    def hit_of(aim_points):
        r = trace(system, origin, aim_points - origin, wl_nm, record_indices=(si,))
        return r.records[si][0], r

    aim = target.copy()
    act, res = hit_of(aim)
    jac = None
    # 只比较横向 (x,y) 坐标：球面上的 z 偏移是 sag，与网格点本来就不重合
    err = np.abs(target[:, :2] - act[:, :2])
    for it in range(iters):
        good = np.isfinite(err).all(axis=1)
        max_err = float(np.max(err[good])) if np.any(good) else np.inf
        if max_err < tol:
            break
        if jac is None or it == iters // 2:
            # 用中心差分估算平均雅可比（2x2）
            ex = np.array([delta, 0.0, 0.0])
            ey = np.array([0.0, delta, 0.0])
            a_xp, _ = hit_of(aim + ex)
            a_xm, _ = hit_of(aim - ex)
            a_yp, _ = hit_of(aim + ey)
            a_ym, _ = hit_of(aim - ey)
            jac = np.array(
                [
                    [np.median((a_xp[:, 0] - a_xm[:, 0]) / (2 * delta)),
                     np.median((a_yp[:, 0] - a_ym[:, 0]) / (2 * delta))],
                    [np.median((a_xp[:, 1] - a_xm[:, 1]) / (2 * delta)),
                     np.median((a_yp[:, 1] - a_ym[:, 1]) / (2 * delta))],
                ]
            )
        inv = np.linalg.inv(jac)
        corr = (inv @ (target[:, :2] - act[:, :2]).T).T
        aim[good, 0] += corr[good, 0]
        aim[good, 1] += corr[good, 1]
        act, res = hit_of(aim)
        err = np.abs(target[:, :2] - act[:, :2])

    hit_target = np.isfinite(err).all(axis=1) & (np.max(err, axis=1) < 1e-6)
    valid = hit_target & res.alive

    opl_mat = np.full(mask.shape, np.nan)
    opl_mat[mask] = np.where(valid, res.opl, np.nan)
    # OPD：扣掉最小二乘平面（piston + tilt）
    a, b, c = analysis.fit_plane(U, V, opl_mat, mask=np.isfinite(opl_mat))
    opd = opl_mat - (a * U + b * V + c)
    opd[~np.isfinite(opd)] = np.nan

    return {
        "U": U,
        "V": V,
        "mask": mask & np.isfinite(opd),
        "opd_mm": opd,
        "opl_mm": opl_mat,
        "plane": (a, b, c),
        "r_pupil": r_target,
        "n_pupil": n_pupil,
        "aim_error_mm": float(np.nanmax(err)) if err.size else np.nan,
        "valid_fraction": float(valid.mean()),
        "aim_jacobian": jac,
    }


def psf_from_opd(
    U: np.ndarray,
    V: np.ndarray,
    opd_mm: np.ndarray,
    mask: np.ndarray,
    wl_nm: float,
    z_ref_mm: float,
    pupil_scale: float = 1.0,
    pad: int = 4,
) -> dict:
    """由 OPD 计算 PSF；同时给出理想（无像差）PSF 作参考。"""
    wl_mm = wl_nm * 1e-6
    dp = float(U[0, 1] - U[0, 0]) * abs(pupil_scale)  # 出瞳面上的网格间距
    n_pix = U.shape[0]
    n_fft = int(2 ** np.ceil(np.log2(n_pix * pad)))

    field_ideal = np.zeros((n_fft, n_fft), dtype=complex)
    field_real = np.zeros((n_fft, n_fft), dtype=complex)
    i0 = (n_fft - n_pix) // 2
    sl = slice(i0, i0 + n_pix)

    amp = np.zeros_like(mask, dtype=float)
    phase = np.zeros_like(mask, dtype=complex)
    amp[mask] = 1.0
    phase[mask] = np.exp(-2j * np.pi * opd_mm[mask] / wl_mm)
    field_ideal[sl, sl] = amp
    field_real[sl, sl] = amp * phase

    psf_ideal = np.abs(np.fft.fftshift(np.fft.fft2(field_ideal, s=(n_fft, n_fft)))) ** 2
    psf_real = np.abs(np.fft.fftshift(np.fft.fft2(field_real, s=(n_fft, n_fft)))) ** 2

    psf_ideal /= psf_ideal.sum()
    energy = psf_real.sum()
    psf_real /= energy

    # 像面采样间隔：x = lambda * z / (N * dp)
    dx_mm = wl_mm * float(z_ref_mm) / (n_fft * dp)
    coord = (np.arange(n_fft) - n_fft // 2) * dx_mm * 1e3  # um

    # 有效光瞳半径（按面积等效）
    r_eff = float(np.sqrt(mask.sum() * (dp * 1e3) ** 2 / np.pi))  # um
    strehl = float(psf_real.max() / psf_ideal.max()) if psf_ideal.max() > 0 else float("nan")
    rms_opd = float(np.sqrt(np.nanmean((opd_mm[mask] - np.nanmean(opd_mm[mask])) ** 2)))

    return {
        "psf": psf_real,
        "psf_ideal": psf_ideal,
        "coord_um": coord,
        "dx_um": dx_mm * 1e3,
        "strehl": strehl,
        "rms_opd_mm": rms_opd,
        "rms_opd_waves": rms_opd * 1e6 / wl_nm,
        "r_eff_um": r_eff,
        "airy_radius_um": 0.61 * wl_nm * 1e-3 / (r_eff / (z_ref_mm * 1e3)),
        "n_fft": n_fft,
    }


def radial_profile(psf: np.ndarray, coord_um: np.ndarray, n_bins: int = 200,
                   r_max: float | None = None) -> tuple[np.ndarray, np.ndarray]:
    """对 PSF 做径向平均（像素中心为原点）。空环用插值补齐，避免 log 图上出现断点。"""
    n = psf.shape[0]
    c = n // 2
    y, x = np.mgrid[0:n, 0:n]
    r = np.hypot(x - c, y - c) * (coord_um[1] - coord_um[0])
    rmax = float(r.max()) if r_max is None else float(r_max)
    edges = np.linspace(0.0, rmax, n_bins + 1)
    idx = np.clip(np.digitize(r.ravel(), edges) - 1, 0, n_bins - 1)
    vals = psf.ravel()
    keep = r.ravel() <= rmax
    prof = np.zeros(n_bins)
    area = np.zeros(n_bins)
    np.add.at(prof, idx[keep], vals[keep])
    np.add.at(area, idx[keep], 1.0)
    centers = 0.5 * (edges[:-1] + edges[1:])
    have = area > 0
    with np.errstate(invalid="ignore", divide="ignore"):
        prof = prof / area
    if np.any(have):
        prof = np.interp(centers, centers[have], prof[have])
    return centers, prof


def encircled_energy_psf(psf: np.ndarray, dx_um: float, n_radii: int = 300) -> tuple[np.ndarray, np.ndarray]:
    """PSF 的圈入能量（归一化到 1）。"""
    n = psf.shape[0]
    c = n // 2
    y, x = np.mgrid[0:n, 0:n]
    r = np.hypot(x - c, y - c) * dx_um
    radii = np.linspace(0.0, r.max(), n_radii)
    order = np.argsort(r.ravel())
    rs = r.ravel()[order]
    ws = psf.ravel()[order]
    cs = np.cumsum(ws)
    cs = cs / cs[-1]
    ee = np.interp(radii, rs, cs, left=0.0, right=1.0)
    return radii, ee


def evaluate_focus(system: LensSystem, wl_nm: float, object_distance: float, n_pupil: int = 64,
                   object_height: float = 0.0) -> dict:
    """在当前像距下算 OPD/PSF 的核心指标（Strehl、RMS 波像差）。"""
    grid = sample_pupil_grid(system, wl_nm, object_distance, object_height=object_height, n_pupil=n_pupil)
    z_xp, r_xp = system.exit_pupil(wl_nm)
    z_ref = float(system.z[-1] - z_xp)
    out = psf_from_opd(
        grid["U"], grid["V"], grid["opd_mm"], grid["mask"], wl_nm, z_ref,
        pupil_scale=r_xp / grid["r_pupil"], pad=2,
    )
    out.update({"grid": grid, "z_xp": z_xp, "r_xp": r_xp, "z_ref": z_ref})
    return out


def focus_scan(system: LensSystem, wl_nm: float, object_distance: float, t_center: float,
               half_range: float = 1.5, n_steps: int = 9, n_pupil: int = 64,
               object_height: float = 0.0) -> tuple[float, list[tuple[float, float]]]:
    """沿像距扫描 Strehl，返回 (衍射最佳像距, [(t, strehl), ...])。

    Strehl 最大处就是波动光学意义下的\"合焦\"位置，往往与几何 RMS 最小处略有差异。
    """
    base = system.copy()
    table = []
    for t in np.linspace(t_center - half_range, t_center + half_range, n_steps):
        base.image_distance = float(t)
        res = evaluate_focus(base, wl_nm, object_distance, n_pupil=n_pupil, object_height=object_height)
        table.append((float(t), float(res["strehl"])))
    best = max(table, key=lambda kv: kv[1] if np.isfinite(kv[1]) else -1.0)
    return best[0], table