"""三维离轴元件与非顺序追迹（不依赖共轴假设）。

与 :mod:`lenssim.tracer` 的分工
--------------------------------
``tracer`` / ``tracer_numba`` 假设光轴为 +z、球心落在光轴上、面按厚度依次排列，
只能表示共轴旋转对称系统。本模块把每个元件当作带**完整姿态**（平移 + 三轴旋转）
的独立 3D 物体，光路顺序由「最近交点」或显式序列决定，因此可以表示离轴镜、
平面光栅、倾斜探测器这类非旋转对称结构（例：Czerny-Turner 光谱仪）。

几何约定
--------
* 姿态 ``(x,y,z,rx,ry,rz)``：先绕 x、再绕 y、最后绕 z（与 optiland 的
  ``CoordinateSystem.globalize`` 一致，角度单位为**弧度**）。
* 元件局部坐标系中面顶点在原点、法线为 +z；孔径在局部 (x, y) 上判定。
* 长度 mm，波长 μm（光栅色散的量纲需要 μm），功率 W。
* 光栅方程采用 :math:`\\sin\\alpha+\\sin\\beta=m\\lambda/d`（入射与衍射分居法线两侧，
  即 C-T 构型）；该约定已用 optiland 0.6.3 的 ``gratingdiffract`` 数值对拍。

能量
----
每条光线的功率存放在数组 ``w`` 中：每次反射/衍射乘以元件效率，被孔径裁剪则置 0。
``intensity`` 不参与计算，避免与 optiland 的 Fresnel 约定耦合。
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field

import numpy as np

_EPS_T = 1.0e-6


# --------------------------------------------------------------------- 姿态
def rotation_matrix(rx: float, ry: float, rz: float) -> np.ndarray:
    """局部 → 全局旋转矩阵 ``Rz(rz) @ Ry(ry) @ Rx(rx)``（rad）。"""
    cx, sx = math.cos(rx), math.sin(rx)
    cy, sy = math.cos(ry), math.sin(ry)
    cz, sz = math.cos(rz), math.sin(rz)
    mx = np.array([[1.0, 0.0, 0.0], [0.0, cx, -sx], [0.0, sx, cx]])
    my = np.array([[cy, 0.0, sy], [0.0, 1.0, 0.0], [-sy, 0.0, cy]])
    mz = np.array([[cz, -sz, 0.0], [sz, cz, 0.0], [0.0, 0.0, 1.0]])
    return mz @ my @ mx


def _unit(v: np.ndarray) -> np.ndarray:
    n = np.linalg.norm(v)
    return v / n if n > 0 else v


# --------------------------------------------------------------------- 元件
@dataclass
class Element:
    """一个带姿态的三维光学元件。

    kind:
        ``mirror``   反射面（球面或平面）
        ``grating``  平面反射光栅
        ``detector`` 探测面（只记录命中，不改变方向）
        ``dummy``    不参与求交的占位（用于布局标注）
    """

    name: str
    kind: str
    x: float = 0.0
    y: float = 0.0
    z: float = 0.0
    rx: float = 0.0          # rad
    ry: float = 0.0          # rad
    rz: float = 0.0          # rad
    radius: float | None = None      # 曲率半径 mm；None = 平面
    conic: float = 0.0

    aperture: str = "circle"          # circle | rect
    semi_aperture: float = 1.0e4      # mm（circle）
    width: float = 1.0e4              # mm（rect, 局部 x）
    height: float = 1.0e4             # mm（rect, 局部 y）

    # 光栅
    grating_order: int = 1
    grating_period_um: float = 1.0
    groove_angle_deg: float = 0.0     # 光栅矢量在局部 xy 内的方位角
    grating_vector_sign: float = 1.0  # 色散方向校准（+1 / -1）

    efficiency: float = 1.0           # 反射率 / 衍射效率 / 探测器 QE
    comment: str = ""

    # 缓存
    _R: np.ndarray | None = field(default=None, repr=False)
    _P: np.ndarray | None = field(default=None, repr=False)

    @property
    def matrix(self) -> np.ndarray:
        if self._R is None:
            self._R = rotation_matrix(self.rx, self.ry, self.rz)
        return self._R

    @property
    def origin(self) -> np.ndarray:
        if self._P is None:
            self._P = np.array([self.x, self.y, self.z], dtype=float)
        return self._P

    @property
    def normal(self) -> np.ndarray:
        """全局法线（局部 +z 映射到全局）。"""
        return self.matrix[:, 2]

    @property
    def grating_vector(self) -> np.ndarray:
        """局部系内的光栅矢量（单位向量，位于局部 xy 平面）。"""
        a = math.radians(self.groove_angle_deg)
        return self.grating_vector_sign * np.array([math.cos(a), math.sin(a), 0.0])

    # ------------------------------------------------------------- 几何基元
    def _to_local(self, p: np.ndarray) -> np.ndarray:
        return (p - self.origin) @ self.matrix

    def _to_global(self, p: np.ndarray) -> np.ndarray:
        return p @ self.matrix.T + self.origin

    def _inside(self, p_local: np.ndarray) -> np.ndarray:
        x, y = p_local[:, 0], p_local[:, 1]
        if self.aperture == "rect":
            return (np.abs(x) <= 0.5 * self.width) & (np.abs(y) <= 0.5 * self.height)
        return (x * x + y * y) <= self.semi_aperture ** 2

    # ------------------------------------------------------------- 求交
    def intersect(self, pos: np.ndarray, dirs: np.ndarray) -> np.ndarray:
        """返回每条光线打到本元件（且在孔径内）的距离 t；无效为 inf。"""
        n = dirs.shape[0]
        if self.kind == "dummy":
            return np.full(n, np.inf)

        nrm = self.normal
        denom = dirs @ nrm
        pv = (self.origin - pos) @ nrm          # 顶点平面
        with np.errstate(divide="ignore", invalid="ignore"):
            t_vert = pv / denom

        if self.radius is None or abs(self.radius) > 1e12:
            t = np.where(np.isfinite(t_vert) & (t_vert > _EPS_T),
                         t_vert, np.inf)
            hit = pos + t[:, None] * dirs
            ok = self._inside(self._to_local(hit))
            return np.where(ok, t, np.inf)

        # 球面：两个根，优先取「落在孔径内」的最近正根（离轴镜的近根可能落在孔径外）
        center = self.origin + self.radius * nrm
        oc = pos - center
        b = 2.0 * np.einsum("ij,ij->i", dirs, oc)
        c = np.einsum("ij,ij->i", oc, oc) - self.radius ** 2
        disc = b * b - 4.0 * c
        ok_root = disc > 0.0
        sq = np.sqrt(np.maximum(disc, 0.0))
        best = np.full(n, np.inf)
        for t_cand in ((-b - sq) * 0.5, (-b + sq) * 0.5):
            good = ok_root & (t_cand > _EPS_T) & (t_cand < best)
            if not np.any(good):
                continue
            hit = pos + t_cand[:, None] * dirs
            good &= self._inside(self._to_local(hit))
            best = np.where(good, t_cand, best)
        return best

    # ------------------------------------------------------------- 交互
    def interact(self, pos: np.ndarray, dirs: np.ndarray, wls_um: np.ndarray,
                 t: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        """把光线推进到面并按类型改变方向；返回 (新方向, 命中点)。

        未命中的光线（``t = inf/nan``）不做推进也不改方向，由调用方按 mask 忽略。
        """
        finite = np.isfinite(t)
        t_safe = np.where(finite, t, 0.0)
        hit = pos + t_safe[:, None] * dirs
        if self.kind == "detector":
            return dirs, hit

        # 局部系
        d_l = dirs @ self.matrix
        p_l = self._to_local(hit)

        if self.radius is None or abs(self.radius) > 1e12:
            n_l = np.tile(np.array([0.0, 0.0, 1.0]), (d_l.shape[0], 1))
        else:
            center_l = np.array([0.0, 0.0, float(self.radius)])
            n_l = (p_l - center_l) / self.radius
            norm = np.linalg.norm(n_l, axis=1, keepdims=True)
            n_l = n_l / np.maximum(norm, 1e-15)

        # 统一法线朝向入射侧
        flip = np.einsum("ij,ij->i", n_l, d_l) > 0.0
        n_l = np.where(flip[:, None], -n_l, n_l)

        with np.errstate(divide="ignore", invalid="ignore", over="ignore"):
            if self.kind == "grating":
                d_new = _grating_out(d_l, n_l, self.grating_vector, self.grating_order,
                                     wls_um, self.grating_period_um)
            else:  # mirror
                d_new = d_l - 2.0 * np.einsum("ij,ij->i", d_l, n_l)[:, None] * n_l
            d_new = d_new / np.maximum(np.linalg.norm(d_new, axis=1, keepdims=True), 1e-15)
        d_new = np.nan_to_num(d_new, nan=0.0, posinf=0.0, neginf=0.0)
        return d_new @ self.matrix.T, hit

    def to_dict(self) -> dict:
        out = {"name": self.name, "kind": self.kind,
               "pose": [self.x, self.y, self.z,
                        math.degrees(self.rx), math.degrees(self.ry), math.degrees(self.rz)]}
        out["radius"] = self.radius
        out["aperture"] = self.aperture
        out["semi_aperture"] = self.semi_aperture
        if self.kind == "grating":
            out["grating_period_um"] = self.grating_period_um
            out["grating_order"] = self.grating_order
        out["efficiency"] = self.efficiency
        return out


def _grating_out(d_l: np.ndarray, n_l: np.ndarray, g: np.ndarray, m: int,
                 wls_um: np.ndarray, period_um: float) -> np.ndarray:
    """光栅衍射（局部系）。切向加光栅动量，法向按反射符号重建。"""
    # 局部面法线为 +z；光栅矢量 g 在 xy 平面内
    k_par = d_l + (m * wls_um / period_um)[:, None] * g[None, :]
    # 投影到切平面
    k_par = k_par - np.einsum("ij,ij->i", k_par, n_l)[:, None] * n_l
    k2 = np.einsum("ij,ij->i", k_par, k_par)
    feasible = k2 <= 1.0
    kn = np.sqrt(np.maximum(1.0 - k2, 0.0))
    sgn = -np.sign(np.einsum("ij,ij->i", d_l, n_l))
    sgn = np.where(sgn == 0.0, -1.0, sgn)
    out = k_par + (sgn * kn)[:, None] * n_l
    # 不可行的光线方向置 0（由调用方标记为死）
    return np.where(feasible[:, None], out, 0.0)


# --------------------------------------------------------------------- 系统
@dataclass
class Trace3D:
    """3D 追迹结果。"""

    hit: np.ndarray            # (n,3) 终点（探测器上）或最后位置
    directions: np.ndarray     # (n,3)
    weights: np.ndarray        # (n,) 已含效率
    wavelength_um: np.ndarray  # (n,)
    element: np.ndarray        # (n,) 命中的元件下标，-1 = 未命中
    uv: np.ndarray             # (n,2) 探测器局部坐标
    n_bounce: np.ndarray       # (n,)
    n_rays: int

    @property
    def detected(self) -> np.ndarray:
        return (self.element >= 0) & (self.weights > 0.0)

    @property
    def throughput(self) -> float:
        return float(self.weights.sum())

    def summary(self) -> dict:
        det = self.detected
        return {
            "n_rays": int(self.n_rays),
            "n_detected": int(det.sum()),
            "efficiency": float(det.sum() / max(self.n_rays, 1)),
            "power_in": float(self.weights.sum()),
            "mean_bounces": float(self.n_bounce[det].mean()) if det.any() else 0.0,
        }


class System3D:
    """元件集合 + 追迹驱动。

    ``order="sequential"`` 按 ``elements`` 列表顺序逐个交互（C-T 等有确定光路的系统）；
    ``order="nearest"``   每步对所有元件求最近交点（真正的非顺序，可暴露鬼像）。
    """

    def __init__(self, elements: list[Element], max_bounces: int = 8,
                 order: str = "nearest", detector_tol: float = 1e-3,
                 strict: bool = True):
        self.elements = list(elements)
        self.max_bounces = int(max_bounces)
        self.order = order
        self.detector_tol = float(detector_tol)
        # strict=True：顺序追迹时「漏过某个元件」即判为渐晕并终止该光线
        self.strict = bool(strict)
        self._seq = [i for i, e in enumerate(self.elements) if e.kind != "dummy"]

    # ------------------------------------------------------------------
    def trace(self, origin, dirs, wls_um, weights=None, chunk: int = 1 << 18) -> Trace3D:
        origin = np.atleast_2d(np.asarray(origin, dtype=float))
        dirs = np.atleast_2d(np.asarray(dirs, dtype=float))
        if origin.shape[0] == 1 and dirs.shape[0] > 1:
            origin = np.broadcast_to(origin, dirs.shape).copy()
        wls_um = np.broadcast_to(np.atleast_1d(np.asarray(wls_um, float)), (dirs.shape[0],))
        if weights is None:
            weights = np.ones(dirs.shape[0])
        weights = np.broadcast_to(np.asarray(weights, float), (dirs.shape[0],))
        n = dirs.shape[0]
        norm = np.linalg.norm(dirs, axis=1, keepdims=True)
        dirs = dirs / np.maximum(norm, 1e-15)

        out = Trace3D(
            hit=np.empty((n, 3)), directions=np.empty((n, 3)), weights=np.empty(n),
            wavelength_um=wls_um.copy(), element=np.full(n, -1),
            uv=np.full((n, 2), np.nan), n_bounce=np.zeros(n, int), n_rays=n,
        )
        for lo in range(0, n, chunk):
            hi = min(lo + chunk, n)
            res = self._trace_block(origin[lo:hi], dirs[lo:hi], wls_um[lo:hi],
                                    weights[lo:hi].copy())
            out.hit[lo:hi] = res[0]
            out.directions[lo:hi] = res[1]
            out.weights[lo:hi] = res[2]
            out.element[lo:hi] = res[3]
            out.uv[lo:hi] = res[4]
            out.n_bounce[lo:hi] = res[5]
        return out

    # ------------------------------------------------------------------
    def _trace_block(self, pos, dirs, wls, w):
        n = pos.shape[0]
        idx = np.arange(n)
        hit_el = np.full(n, -1)
        uv = np.full((n, 2), np.nan)
        bounce = np.zeros(n, int)
        w = w.copy()
        final_hit = pos.copy()

        if self.order == "sequential":
            for ei in self._seq:
                el = self.elements[ei]
                t = el.intersect(pos, dirs)
                val = np.isfinite(t)
                live = val & (w > 0.0)
                if self.strict:
                    w = np.where(val | (w <= 0.0), w, 0.0)
                if not np.any(live):
                    continue
                d_new, p_new = el.interact(pos, dirs, wls, t)
                pos = np.where(live[:, None], p_new, pos)
                dirs = np.where(live[:, None], d_new, dirs)
                w = np.where(live, w * el.efficiency, w)
                final_hit = np.where(live[:, None], p_new, final_hit)
                bounce = np.where(live, bounce + 1, bounce)
                if el.kind == "detector":
                    hit_el = np.where(live, ei, hit_el)
                    uv = np.where(live[:, None], el._to_local(p_new)[:, :2], uv)
            return final_hit, dirs, w, hit_el, uv, bounce

        # ---- nearest：每步对所有元件求最近正交点 ----
        for _ in range(self.max_bounces):
            active = w > 0.0
            if not np.any(active):
                break
            ts = np.full((len(self._seq), n), np.inf)
            for j, ei in enumerate(self._seq):
                ts[j] = self.elements[ei].intersect(pos, dirs)
            j_best = np.argmin(ts, axis=0)
            t_best = ts[j_best, idx]
            valid = np.isfinite(t_best) & active
            if not np.any(valid):
                break
            for j, ei in enumerate(self._seq):
                el = self.elements[ei]
                sel = valid & (j_best == j)
                if not np.any(sel):
                    continue
                d_new, p_new = el.interact(pos, dirs, wls, t_best)
                pos = np.where(sel[:, None], p_new, pos)
                dirs = np.where(sel[:, None], d_new, dirs)
                w = np.where(sel, w * el.efficiency, w)
                final_hit = np.where(sel[:, None], p_new, final_hit)
                bounce = np.where(sel, bounce + 1, bounce)
                if el.kind == "detector":
                    hit_el = np.where(sel, ei, hit_el)
                    uv = np.where(sel[:, None], el._to_local(p_new)[:, :2], uv)
            # 命中探测器后停止
            if np.all((hit_el >= 0) | ~valid):
                break

        # 非顺序模式：跑满 max_bounces 仍没到探测器的光线不再携带功率
        w = np.where(hit_el >= 0, w, 0.0)
        return final_hit, dirs, w, hit_el, uv, bounce


# --------------------------------------------------------------------- 工具
def aim_disc(center: np.ndarray, normal: np.ndarray, radius: float,
             n: int, rng: np.random.Generator) -> tuple[np.ndarray, float]:
    """在 3D 圆盘内面积均匀取点，返回 (点, 单位面积元)。"""
    center = np.asarray(center, float)
    nrm = _unit(np.asarray(normal, float))
    # 构造圆盘内的两个正交基
    helper = np.array([1.0, 0.0, 0.0])
    if abs(nrm @ helper) > 0.9:
        helper = np.array([0.0, 1.0, 0.0])
    e1 = _unit(np.cross(nrm, helper))
    e2 = np.cross(nrm, e1)
    r = radius * np.sqrt(rng.random(n))
    a = 2.0 * np.pi * rng.random(n)
    pts = center + np.outer(r * np.cos(a), e1) + np.outer(r * np.sin(a), e2)
    return pts, math.pi * radius * radius / n