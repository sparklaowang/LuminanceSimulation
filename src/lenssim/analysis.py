"""像质与辐射度分析：弥散斑、圈入能量、Airy 参考、cos^4 定律、能量守恒。"""

from __future__ import annotations

import numpy as np
from scipy import special


# ---------------------------------------------------------------------- 弥散斑
def weighted_rms_radius(x: np.ndarray, y: np.ndarray, w: np.ndarray | None = None) -> float:
    if x.size == 0:
        return float("nan")
    if w is None:
        w = np.ones_like(x)
    w = np.asarray(w, dtype=float)
    rs = np.hypot(x, y)
    return float(np.sqrt(np.sum(w * rs * rs) / np.sum(w)))


def centroid(x: np.ndarray, y: np.ndarray, w: np.ndarray | None = None) -> tuple[float, float]:
    if w is None:
        w = np.ones_like(x)
    sw = np.sum(w)
    return float(np.sum(w * x) / sw), float(np.sum(w * y) / sw)


def encircled_energy(
    x: np.ndarray, y: np.ndarray, w: np.ndarray | None = None, n_radii: int = 200, r_max: float | None = None
):
    """返回 (半径数组 um, 归一化圈入能量数组)。"""
    if w is None:
        w = np.ones_like(x)
    if r_max is None:
        r_max = float(np.max(np.hypot(x, y))) * 1.02 + 1e-9
    radii = np.linspace(0.0, r_max, n_radii)
    rs = np.hypot(x, y)
    order = np.argsort(rs)
    rs_s, w_s = rs[order], np.asarray(w)[order]
    csum = np.cumsum(w_s)
    csum = csum / csum[-1]
    ee = np.interp(radii, rs_s, csum, left=0.0, right=1.0)
    return radii, ee


# ---------------------------------------------------------------------- 衍射参考
def airy_radius_first_zero(wl_nm: float, na: float) -> float:
    """Airy 第一暗环**半径**，单位 um（输入波长 nm）。"""
    return 0.61 * float(wl_nm) * 1e-3 / float(na)


def airy_intensity(r_um: np.ndarray, wl_nm: float, na: float) -> np.ndarray:
    """归一化 Airy 强度分布 I(r)/I(0)，r 单位 um。"""
    v = 2.0 * np.pi * na * (np.asarray(r_um, dtype=float) * 1e3) / float(wl_nm)
    out = np.ones_like(v)
    nz = v > 1e-12
    out[nz] = (2.0 * special.j1(v[nz]) / v[nz]) ** 2
    return out


# ---------------------------------------------------------------------- 辐射度理论
def cos4_relative_illumination(theta_deg) -> np.ndarray:
    """薄透镜（光瞳贴合透镜、小孔径）的经典相对照度 cos^4。

    注意：cos^4 是小孔径近似；NA=0.1 时大口径下实测落下降会明显小于 cos^4，
    因此本仓库同时给出 cos^2 作为下界参考（见 README）。
    """
    return np.cos(np.deg2rad(np.asarray(theta_deg, dtype=float))) ** 4


def cos2_relative_illumination(theta_deg) -> np.ndarray:
    """cos^2 参考曲线（有限共轭 + 面光源时的另一个常用上界）。"""
    return np.cos(np.deg2rad(np.asarray(theta_deg, dtype=float))) ** 2


def on_axis_irradiance_luminance(radiance: float, na_image: float) -> float:
    """轴上辐照度 E = pi * L * sin^2(u')  (n'=1)。

    单位与 L 一致：L 取 W/(m^2 sr) 时 E 为 W/m^2。
    """
    s = np.sin(np.arcsin(np.clip(na_image, -1.0, 1.0)))
    return float(np.pi * radiance * s * s)


def fit_plane(u: np.ndarray, v: np.ndarray, z: np.ndarray, mask: np.ndarray | None = None):
    """对 z(u,v) 做最小二乘平面拟合，返回 (a, b, c) 使 z ≈ a*u + b*v + c。"""
    if mask is not None:
        u, v, z = u[mask], v[mask], z[mask]
    A = np.column_stack([u, v, np.ones_like(u)])
    coef, *_ = np.linalg.lstsq(A, z, rcond=None)
    return float(coef[0]), float(coef[1]), float(coef[2])


def strehl_from_rms(rms_wave_mm: float, wl_nm: float) -> float:
    """Marechal 近似：Strehl ≈ exp[-(2*pi*sigma/lambda)^2]。"""
    return float(np.exp(-((2.0 * np.pi * rms_wave_mm * 1e6 / float(wl_nm)) ** 2)))


def airy_encircled_energy(r_um, wl_nm: float, na: float) -> np.ndarray:
    """理想 Airy 斑的圈入能量（解析式 EE(v)=1-J0(v)^2-J1(v)^2，v=2*pi*NA*r/lambda）。"""
    v = 2.0 * np.pi * na * (np.asarray(r_um, dtype=float) * 1e3) / float(wl_nm)
    return 1.0 - special.j0(v) ** 2 - special.j1(v) ** 2