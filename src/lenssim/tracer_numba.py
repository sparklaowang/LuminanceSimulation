"""numba 加速的顺序追迹内核（与 tracer.py 的 numpy 版本逐条等价）。

为什么快
--------
numpy 版本每个面要开十几个 (N,3) 临时数组（求交、法线、归一化、Snell 各几趟），
是彻头彻尾的**访存**负载：单核约 0.55 Mrays/s。这里把一条光线压在 6 个标量寄存器里
走完全部面，编译成机器码，实测约 6~9 Mrays/s（≈12~16×）。

接口：`NumbaTracer(system, baffles).trace(origins, dirs, wl_nm, chunk)` → TraceResult，
字段与 tracer.trace 完全一致（除 records：需要逐面记录时请回退 numpy 版本）。
"""

from __future__ import annotations

import numpy as np

from .baffle import Baffle
from .tracer import TraceResult, _baffles_per_surface

try:  # pragma: no cover
    from numba import njit

    _HAVE_NUMBA = True
except Exception:  # pragma: no cover
    _HAVE_NUMBA = False

    def njit(*a, **k):
        def deco(f):
            return f

        return deco


_TINY = 1e-9


@njit(cache=True, fastmath=True, nogil=True)
def _trace_batch(
    ox, oy, oz, dx, dy, dz, wl_idx,
    zs, radius, semi, is_image, n_table,
    seg_baf, baf_kind, baf_z, baf_rin, baf_rout, baf_z0, baf_z1,
    out_hx, out_hy, out_hz, out_dx, out_dy, out_dz, out_opl,
    out_alive, out_blocked, out_baf,
) -> None:
    n = ox.size
    n_surf = zs.size
    n_baf_col = seg_baf.shape[1]
    for i in range(n):
        px = ox[i]
        py = oy[i]
        pz = oz[i]
        qx = dx[i]
        qy = dy[i]
        qz = dz[i]
        nor = np.sqrt(qx * qx + qy * qy + qz * qz)
        if nor < 1e-30:
            out_alive[i] = False
            continue
        qx /= nor
        qy /= nor
        qz /= nor

        alive = True
        blocked = -1
        baf_hit = -1
        opl = 0.0
        n_cur = 1.0
        wi = wl_idx[i]

        for s in range(n_surf):
            zs_s = zs[s]
            R = radius[s]
            cz = 0.0
            if R == 0.0:  # 平面
                if qz > -1e-14 and qz < 1e-14:
                    alive = False
                    break
                t = (zs_s - pz) / qz
            else:  # 球面
                cz = zs_s + R
                ax = px
                ay = py
                az = pz - cz
                b = 2.0 * (ax * qx + ay * qy + az * qz)
                c = ax * ax + ay * ay + az * az - R * R
                disc = b * b - 4.0 * c
                if disc < 0.0:
                    alive = False
                    break
                sq = np.sqrt(disc)
                t2 = 0.5 * (-b - sq)
                t1 = 0.5 * (-b + sq)
                t = t2 if t2 > _TINY else t1
            if not np.isfinite(t) or t <= _TINY:
                alive = False
                break

            # ---- 本段上的遮挡屏 ----
            for k in range(n_baf_col):
                j = seg_baf[s, k]
                if j < 0:
                    continue
                if baf_kind[j] == 0:  # 平面挡板
                    qzb = qz
                    if qzb > -1e-14 and qzb < 1e-14:
                        continue
                    tb = (baf_z[j] - pz) / qzb
                    if tb > _TINY and tb <= t:
                        rx = px + tb * qx
                        ry = py + tb * qy
                        r = np.sqrt(rx * rx + ry * ry)
                        if r > baf_rin[j] and r < baf_rout[j]:
                            alive = False
                            baf_hit = j
                            break
                else:  # 圆柱镜筒
                    R_b = baf_rin[j]
                    if R_b <= 0.0:
                        continue
                    a2 = qx * qx + qy * qy
                    if a2 <= 1e-14:
                        continue
                    b2 = 2.0 * (px * qx + py * qy)
                    c2 = px * px + py * py - R_b * R_b
                    d2 = b2 * b2 - 4.0 * a2 * c2
                    if d2 <= 0.0:
                        continue
                    s2 = np.sqrt(d2)
                    for sgn in (-1.0, 1.0):
                        tt = (-b2 + sgn * s2) / (2.0 * a2)
                        if tt > _TINY and tt <= t:
                            zc = pz + tt * qz
                            if zc >= baf_z0[j] and zc <= baf_z1[j]:
                                alive = False
                                baf_hit = j
                                break
                    if not alive:
                        break
            if not alive:
                break

            # ---- 推进到本面 ----
            hx = px + t * qx
            hy = py + t * qy
            hz = pz + t * qz
            opl += n_cur * t

            if hx * hx + hy * hy > semi[s] * semi[s]:  # 口径裁剪
                alive = False
                blocked = s
                break

            if is_image[s]:
                px = hx
                py = hy
                pz = hz
                break

            # ---- 法线（指向入射侧）----
            if R == 0.0:
                nx = 0.0
                ny = 0.0
                nz = -1.0
            else:
                nx = hx
                ny = hy
                nz = hz - cz
                nn = np.sqrt(nx * nx + ny * ny + nz * nz)
                if nn < 1e-30:
                    alive = False
                    break
                nx /= nn
                ny /= nn
                nz /= nn
            if qx * nx + qy * ny + qz * nz > 0.0:
                nx = -nx
                ny = -ny
                nz = -nz

            # ---- Snell ----
            cos_i = -(qx * nx + qy * ny + qz * nz)
            if cos_i < 0.0:
                cos_i = 0.0
            n2 = n_table[wi, s]
            mu = n_cur / n2
            sin2t = mu * mu * (1.0 - cos_i * cos_i)
            if sin2t > 1.0:  # 全反射
                alive = False
                blocked = s
                break
            cos_t = np.sqrt(1.0 - sin2t)
            f = mu * cos_i - cos_t
            qx = mu * qx + f * nx
            qy = mu * qy + f * ny
            qz = mu * qz + f * nz
            nn = np.sqrt(qx * qx + qy * qy + qz * qz)
            if nn < 1e-30:
                alive = False
                break
            qx /= nn
            qy /= nn
            qz /= nn
            n_cur = n2
            px = hx
            py = hy
            pz = hz

        out_hx[i] = px
        out_hy[i] = py
        out_hz[i] = pz
        out_dx[i] = qx
        out_dy[i] = qy
        out_dz[i] = qz
        out_opl[i] = opl
        out_alive[i] = alive
        out_blocked[i] = blocked
        out_baf[i] = baf_hit


class NumbaTracer:
    """把 LensSystem/挡板编译成扁平数组，逐块调用 jit 内核。"""

    def __init__(self, system, baffles: list | None = None):
        self.system = system
        self.baffles = list(baffles or [])
        zs = np.asarray(system.z, dtype=np.float64)
        self.zs = zs
        self.radius = np.asarray([0.0 if s.is_plane else float(s.radius) for s in system.surfaces],
                                 dtype=np.float64)
        self.semi = np.asarray([float(s.semi_aperture) for s in system.surfaces], dtype=np.float64)
        self.is_image = np.asarray([bool(s.is_image) for s in system.surfaces], dtype=np.bool_)

        # 每段的挡板索引表
        per_seg = _baffles_per_surface(self.baffles, system.z)
        n_col = max((len(x) for x in per_seg), default=0)
        self.seg_baf = np.full((zs.size, max(n_col, 1)), -1, dtype=np.int64)
        for i, lst in enumerate(per_seg):
            for k, (j, _b) in enumerate(lst):
                self.seg_baf[i, k] = j

        self.baf_kind = np.asarray([0 if b.kind != "tube" else 1 for b in self.baffles],
                                   dtype=np.int64)
        inf = 1e30
        self.baf_z = np.asarray([0.0 if b.z is None else float(b.z) for b in self.baffles],
                                dtype=np.float64)
        self.baf_rin = np.asarray([float(b.r_inner) for b in self.baffles], dtype=np.float64)
        self.baf_rout = np.asarray([inf if not np.isfinite(b.r_outer) else float(b.r_outer)
                                    for b in self.baffles], dtype=np.float64)
        self.baf_z0 = np.asarray([0.0 if b.z_start is None else float(b.z_start)
                                  for b in self.baffles], dtype=np.float64)
        self.baf_z1 = np.asarray([0.0 if b.z_end is None else float(b.z_end)
                                  for b in self.baffles], dtype=np.float64)

    # ------------------------------------------------------------------ 追迹
    def glass_table(self, wl_nm: np.ndarray):
        """返回 (n_table[nuq, n_surf], wl_idx[N])。"""
        uniq, inv = np.unique(np.asarray(wl_nm, dtype=np.float64), return_inverse=True)
        n_surf = self.zs.size
        n_table = np.empty((uniq.size, n_surf), dtype=np.float64)
        names = [s.glass for s in self.system.surfaces]
        cache: dict[tuple[str, float], float] = {}
        for i, lam in enumerate(uniq):
            for s in range(n_surf):
                key = (str(names[s]), float(lam))
                val = cache.get(key)
                if val is None:
                    val = float(np.ravel(self.system.index_after(s, np.array([lam])))[0])
                    cache[key] = val
                n_table[i, s] = val
        return n_table, inv

    def trace(self, origins, directions, wl_nm, chunk: int = 1_000_000) -> TraceResult:
        origins = np.atleast_2d(np.asarray(origins, dtype=np.float64))
        dirs = np.asarray(directions, dtype=np.float64)
        n = origins.shape[0]
        if dirs.ndim == 1:
            dirs = np.broadcast_to(dirs, origins.shape).copy()
        wl = np.broadcast_to(np.asarray(wl_nm, dtype=np.float64), (n,))
        n_table, wl_idx = self.glass_table(wl)

        hit = np.empty((n, 3), dtype=np.float64)
        dirs_out = np.empty((n, 3), dtype=np.float64)
        opl = np.empty(n, dtype=np.float64)
        alive = np.empty(n, dtype=np.bool_)
        blocked = np.empty(n, dtype=np.int64)
        baf = np.empty(n, dtype=np.int64)

        for start in range(0, n, chunk):
            stop = min(start + chunk, n)
            m = stop - start
            _trace_batch(
                np.ascontiguousarray(origins[start:stop, 0]),
                np.ascontiguousarray(origins[start:stop, 1]),
                np.ascontiguousarray(origins[start:stop, 2]),
                np.ascontiguousarray(dirs[start:stop, 0]),
                np.ascontiguousarray(dirs[start:stop, 1]),
                np.ascontiguousarray(dirs[start:stop, 2]),
                np.ascontiguousarray(wl_idx[start:stop]),
                self.zs, self.radius, self.semi, self.is_image, n_table,
                self.seg_baf, self.baf_kind, self.baf_z, self.baf_rin, self.baf_rout,
                self.baf_z0, self.baf_z1,
                hit[start:stop, 0], hit[start:stop, 1], hit[start:stop, 2],
                dirs_out[start:stop, 0], dirs_out[start:stop, 1], dirs_out[start:stop, 2],
                opl[start:stop], alive[start:stop], blocked[start:stop], baf[start:stop],
            )
        _ = m
        return TraceResult(hit=hit, directions=dirs_out, opl=opl, alive=alive,
                           blocked_at=blocked, n_rays=n, records={}, baffle_blocked=baf)


def available() -> bool:
    return _HAVE_NUMBA