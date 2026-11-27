"""直射杂光（不经镜头、直接落到像面）的辐照度估算。

为什么需要它
------------
顺序追迹里"没进镜头的"光线会被镜筒/光阑挡掉（也就是默认已经装了围挡）。
但如果镜头外围没有不透明围挡，面光源的光会**绕过镜头直接照到像面上**，
在窄发散角光源下这部分往往比成像光强好几个数量级，会让"像"完全被淹没。
本模块用解析（准蒙特卡洛）方式算这部分照度，与顺序追迹的成像分量互不重复：

    E(P) = ∫_source L(θ) · cosθ_P · cosθ_S / d² · dA

* L(θ)：朗伯源恒为 L；限定发散角时，只有 S→P 方向落在锥内才取 L，否则为 0。
* 若线段 P→S 穿过镜头通光孔径（z 在镜片范围内且半径 < 前组半口径），
  该方向属于折射成像光，这里跳过（由 tracer 的成像分量统计）。
"""

from __future__ import annotations

import numpy as np

from .system import LensSystem


def direct_irradiance(
    system: LensSystem,
    detector,
    source,
    baffle: bool = False,
    n_samples: int = 400,
    chunk_bins: int = 2000,
    rng: np.random.Generator | None = None,
    baffles: list | None = None,
) -> dict:
    """返回 {'E': (ny,nx) 直射辐照度 W/m^2, 'power': 落在探测器上的直射功率 W}。

    baffle=True 时直接返回全零（表示镜头外围装了不透明围挡，直射光被完全遮挡）。
    baffles 给出时按真实几何判定：任何被遮挡屏截断的路径都跳过。
    """
    nx = detector.centers_x.size
    ny = detector.centers_y.size
    E = np.zeros((ny, nx), dtype=float)

    if baffle:
        return {"E": E, "power": 0.0, "samples": 0, "shadowed": 0}

    rng = rng or np.random.default_rng(0)
    z_img = float(system.z[-1])
    z_src = float(source.plane_z)
    baffles = list(baffles or [])

    # 镜头轴向范围与遮挡半径（用前组最大半口径；镜头以外视为空）
    z_front = float(system.z[0])
    z_rear = float(system.z[-2])
    r_lens = float(np.max([s.semi_aperture for s in system.surfaces[:-1]]))

    area_m2 = source.area  # 物理发光面积
    cos_u = float(np.cos(source.emission_half_angle))
    n_cone = getattr(source, "emission_na", None) is not None
    has_pattern = bool(getattr(source, "has_pattern", False))

    X, Y = np.meshgrid(detector.centers_x, detector.centers_y)
    px = X.ravel()
    py = Y.ravel()
    n_bins = px.size
    shadowed = 0

    for start in range(0, n_bins, chunk_bins):
        stop = min(start + chunk_bins, n_bins)
        m = stop - start
        P = np.stack([px[start:stop], py[start:stop], np.full(m, z_img)], axis=1)  # (m,3)

        # 源面上均匀取点（全源面，不是抽样域）
        if source.shape == "rect":
            w, h = source.size
            Sx = (rng.random((m, n_samples)) - 0.5) * w
            Sy = (rng.random((m, n_samples)) - 0.5) * h
        else:
            r = (source.diameter / 2.0) * np.sqrt(rng.random((m, n_samples)))
            a = 2.0 * np.pi * rng.random((m, n_samples))
            Sx = r * np.cos(a)
            Sy = r * np.sin(a)
        S = np.stack([Sx, Sy, np.full_like(Sx, z_src)], axis=-1)  # (m,n,3)

        vec = S - P[:, None, :]                 # P -> S (mm)
        d2 = np.einsum("mnk,mnk->mn", vec, vec)
        d = np.sqrt(d2)
        cos_p = np.clip((z_img - z_src) / d, 0.0, None)  # 像面法线与 P->S 的夹角余弦
        cos_s = np.clip((z_img - z_src) / d, 0.0, None)  # 源面法线与 S->P 的夹角余弦

        # 发光锥限制：S->P 方向必须在锥内
        ok = np.ones_like(d, dtype=bool)
        if n_cone:
            ok &= cos_s >= cos_u

        # 镜头遮挡判定：线段在 z_front / z_rear 处的横向半径是否落在通光孔径内
        for zc in (z_front, z_rear):
            t = (z_img - zc) / (z_img - z_src)
            cross = P[:, None, :2] + t * vec[..., :2]
            r_cross = np.hypot(cross[..., 0], cross[..., 1])
            ok &= r_cross > r_lens  # 落在镜头里 -> 属于成像分量，跳过

        # 遮挡屏判定：把线段按 (P -> S) 方向参数化后交给 Baffle 几何
        if baffles:
            length = d  # 已经是线段长度
            unit = vec / np.maximum(d, 1e-12)[..., None]
            for baf in baffles:
                ok &= ~baf.blocks_segment(P[:, None, :], unit, length)

        # E += L(θ,φ) * cosP * cosS / d^2 * dA  (长度换算到米)
        d_m2 = d2 * 1.0e-6
        rad = np.ones_like(d)
        if has_pattern:
            rad = source.angular_factor(vec / np.maximum(d, 1e-12)[..., None])
        contrib = np.where(ok, rad * cos_p * cos_s / d_m2, 0.0)
        E_chunk = contrib.sum(axis=1) * (area_m2 / n_samples)
        shadowed += int((~ok).sum())
        E.ravel()[start:stop] = E_chunk

    return {
        "E": E,
        "power": float(E.sum() * detector.bin_area * 1.0e-6),
        "samples": int(n_bins * n_samples),
        "shadowed": shadowed,
        "r_lens_mm": r_lens,
        "z_lens_mm": [z_front, z_rear],
    }