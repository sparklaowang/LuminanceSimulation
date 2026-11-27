"""Czerny-Turner 光谱仪：离轴三维布局与辐射度量抽样。

与 :mod:`lenssim.optics3d` 的分工
----------------------------------
本模块只负责**把 C-T 光路解算成 ``Element`` 列表**，并给出「辐射度量正确」的
抽样（面积×立体角的天线定理形式）。光线的推进全部交给
:class:`lenssim.optics3d.System3D`，因此同一套布局既可 ``order="sequential"``
（确定光路，做照度仿真），也可 ``order="nearest"``（真正的非顺序，暴露鬼像）。

布局约定
--------
全部解算在 xz 平面内，y 为狭缝高度方向（非色散方向）：

* 光栅顶点在原点，局部法线 +z；入射主光线与法线成 ``alpha``，衍射主光线
  满足 :math:`\\sin\\alpha+\\sin\\beta=m\\lambda/d`（两者在法线同侧）。
* 球面镜的「顶点 = 主光线落点」，孔径以落点为中心 —— 于是主光线必定穿过
  口径中心，离轴量完全由 ``offaxis_deg``（主光线与镜面法线的夹角）控制。
* 狭缝精确落在 M1 的前焦面上（|S-M1| = f1），所以 M1 出射严格准直。
* 探测器位于 M2 的轴上焦点 P2 + d*k_out，d 由 :meth:`Spectrometer.autofocus`
  按最小谱线宽度扫描确定。

辐射度量
--------
单条光线的功率按天线定理（area-to-area）：

    P = L(λ)·dλ · [ dA_slit·cosθ_s · dA_pupil·cosθ_p / r² ]

其中 ``L`` 为狭缝处光谱辐亮度 [W/(m²·sr·nm)]，方括号即 :attr:`SlitBundle.geo`
（单位 m²·sr，与波长无关，因此几何抽样只做一次）。
"""

from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np

from .optics3d import Element, System3D, Trace3D, aim_disc

_Y = np.array([0.0, 1.0, 0.0])


# ---------------------------------------------------------------- 小工具
def _rot_y(v: np.ndarray, ang: float) -> np.ndarray:
    """绕 +y 轴旋转 ``ang`` 弧度。"""
    c, s = math.cos(ang), math.sin(ang)
    return np.array([c * v[0] + s * v[2], v[1], -s * v[0] + c * v[2]])


def _unit(v) -> np.ndarray:
    v = np.asarray(v, dtype=float)
    n = math.sqrt(float(v @ v))
    return v / n if n > 0.0 else v


def _ry_of(normal: np.ndarray) -> float:
    """使 ``Ry(ry) @ ez == normal``（normal 必须位于 xz 平面）。"""
    return math.atan2(float(normal[0]), float(normal[2]))


def _place(el: Element, p) -> None:
    el.x, el.y, el.z = float(p[0]), float(p[1]), float(p[2])
    el._P = None


# ---------------------------------------------------------------- 设计参数
@dataclass
class CTDesign:
    """Czerny-Turner 的几何参数。长度 mm，角度 deg，波长 nm。"""

    f_mm: float = 100.0               # 球面镜焦距（两块镜相同）
    alpha_deg: float = 30.0           # 光栅入射角
    lambda_c_nm: float = 550.0        # 设计中心波长（决定 beta_c）
    groove_per_mm: float = 600.0      # 刻线密度
    order: int = 1                    # 衍射级次
    offaxis_deg: float = 12.0         # 主光线与镜面法线的夹角（离轴量）

    arm1_mm: float | None = None      # M1 顶点 → 光栅 的距离，默认 = f
    arm2_mm: float | None = None      # 光栅 → M2 顶点 的距离，默认 = f
    det_mm: float | None = None       # M2 → 探测器，None = 自动对焦

    beam_radius_mm: float = 9.0       # 照明光束半径（决定 f/# 与光通量）
    mirror_aperture_mm: float = 40.0  # 镜面口径：需容纳光束 + 谱线横移
    grating_size_mm: float = 32.0
    det_width_mm: float = 26.0
    det_height_mm: float = 10.0

    slit_width_mm: float = 0.02       # 色散方向
    slit_height_mm: float = 4.0       # 狭缝高度（非色散方向）

    mirror_reflectance: float = 0.95
    grating_efficiency: float = 0.75

    lam_min_nm: float = 400.0
    lam_max_nm: float = 700.0

    # -------------------------------------------------------------- 派生量
    @property
    def period_um(self) -> float:
        return 1.0e3 / float(self.groove_per_mm)

    @property
    def beta_c_rad(self) -> float:
        s = math.sin(math.radians(self.alpha_deg)) - self.order * self._lambda_over_period(
            self.lambda_c_nm
        )
        if not -1.0 < s < 1.0:
            raise ValueError(
                f"光栅参数不可实现：sin(beta)={s:.4f}，请减小 alpha 或 groove_per_mm"
            )
        return math.asin(s)

    def _lambda_over_period(self, lam_nm: float) -> float:
        """λ/d（无量纲，λ 用 nm、d 用 mm 时需乘 1e-6）。"""
        return float(lam_nm) * 1.0e-6 * float(self.groove_per_mm)

    def beta_deg(self, lam_nm: float) -> float:
        """给定波长的衍射角（deg）。"""
        s = math.sin(math.radians(self.alpha_deg)) - self.order * self._lambda_over_period(lam_nm)
        return math.degrees(math.asin(float(np.clip(s, -1.0, 1.0))))

    def to_dict(self) -> dict:
        d = {k: getattr(self, k) for k in self.__dataclass_fields__}
        d["period_um"] = self.period_um
        d["beta_c_deg"] = math.degrees(self.beta_c_rad)
        return d


# ---------------------------------------------------------------- 布局解算
@dataclass
class CTLayout:
    """解算后的光路关键点与主光线方向（全部在 xz 平面内）。"""

    slit: np.ndarray
    m1: np.ndarray
    grating: np.ndarray
    m2: np.ndarray
    detector: np.ndarray

    d_in1: np.ndarray       # 狭缝 → M1
    k_i: np.ndarray         # M1 → 光栅（准直）
    k_d: np.ndarray         # 光栅 → M2（中心波长衍射）
    k_out: np.ndarray       # M2 → 探测器
    n1: np.ndarray          # M1 法线（朝来光侧）
    n2: np.ndarray          # M2 法线（朝来光侧）
    n_det: np.ndarray       # 探测器法线（朝来光侧）

    beta_c_deg: float = 0.0
    det_mm: float = 0.0

    def as_dict(self) -> dict:
        return {
            "slit_mm": self.slit.tolist(),
            "m1_mm": self.m1.tolist(),
            "grating_mm": self.grating.tolist(),
            "m2_mm": self.m2.tolist(),
            "detector_mm": self.detector.tolist(),
            "chief_rays": {
                "slit_to_m1": self.d_in1.tolist(),
                "m1_to_grating": self.k_i.tolist(),
                "grating_to_m2": self.k_d.tolist(),
                "m2_to_detector": self.k_out.tolist(),
            },
            "beta_c_deg": self.beta_c_deg,
            "detector_distance_mm": self.det_mm,
        }


def layout(design: CTDesign, det_mm: float | None = None) -> CTLayout:
    """解析解算 C-T 布局。"""
    f = float(design.f_mm)
    a = math.radians(design.alpha_deg)
    b = design.beta_c_rad
    phi = math.radians(design.offaxis_deg)

    k_i = np.array([math.sin(a), 0.0, -math.cos(a)])
    k_d = np.array([math.sin(b), 0.0, math.cos(b)])

    arm1 = float(design.arm1_mm if design.arm1_mm is not None else f)
    arm2 = float(design.arm2_mm if design.arm2_mm is not None else f)

    p1 = -arm1 * k_i
    # 狭缝：把来光方向从 -k_i 绕 y 转 2*phi，使主光线以 phi 入射 M1
    d_in1 = -_rot_y(k_i, 2.0 * phi)
    slit = p1 - f * d_in1
    n1 = _unit(k_i - d_in1)

    p2 = arm2 * k_d
    k_out = _rot_y(k_d, math.pi - 2.0 * phi)
    n2 = _unit(k_out - k_d)

    if det_mm is not None:
        d2 = float(det_mm)
    elif design.det_mm is not None:
        d2 = float(design.det_mm)
    else:
        d2 = f
    det = p2 + d2 * k_out

    return CTLayout(
        slit=slit, m1=p1, grating=np.zeros(3), m2=p2, detector=det,
        d_in1=d_in1, k_i=k_i, k_d=k_d, k_out=k_out,
        n1=n1, n2=n2, n_det=-k_out,
        beta_c_deg=math.degrees(b), det_mm=d2,
    )


# ---------------------------------------------------------------- 元件构造
def build_elements(design: CTDesign, lay: CTLayout) -> list[Element]:
    """按布局生成 4 个 :class:`~lenssim.optics3d.Element`（顺序：M1/GR/M2/DET）。"""
    r = float(design.mirror_aperture_mm) / 2.0
    m1 = Element("M1", "mirror", x=lay.m1[0], z=lay.m1[2], ry=_ry_of(lay.n1),
                 radius=2.0 * design.f_mm, semi_aperture=r,
                 efficiency=design.mirror_reflectance)
    gr = Element("GRATING", "grating", radius=None,
                 semi_aperture=float(design.grating_size_mm) / 2.0,
                 grating_order=int(design.order),
                 grating_period_um=design.period_um,
                 grating_vector_sign=-1.0,
                 efficiency=design.grating_efficiency)
    m2 = Element("M2", "mirror", x=lay.m2[0], z=lay.m2[2], ry=_ry_of(lay.n2),
                 radius=2.0 * design.f_mm, semi_aperture=r,
                 efficiency=design.mirror_reflectance)
    det = Element("DETECTOR", "detector", x=lay.detector[0], z=lay.detector[2],
                  ry=_ry_of(lay.n_det),
                  aperture="rect",
                  width=float(design.det_width_mm),
                  height=float(design.det_height_mm),
                  efficiency=1.0)
    return [m1, gr, m2, det]


# ---------------------------------------------------------------- 辐射度量抽样
@dataclass
class SlitBundle:
    """狭缝发出的光线束（几何部分与波长无关，可复用给所有波长）。"""

    origin: np.ndarray    # (n,3)
    dirs: np.ndarray      # (n,3) 单位向量
    geo: np.ndarray       # (n,)  m²·sr，乘上 L·dλ 即为单条光线功率
    area_mm2: float
    solid_angle_sr: float

    def __len__(self) -> int:
        return int(self.origin.shape[0])


def build_bundle(design: CTDesign, lay: CTLayout, n_slit: int = 60,
                 n_pupil: int = 150, seed: int = 0,
                 aim_radius_mm: float | None = None) -> SlitBundle:
    """从狭缝面均匀取点、朝 M1 口径均匀瞄准（面积×立体角，命中率≈1）。

    ``aim_radius_mm`` 为瞄准圆盘半径，默认取 ``design.beam_radius_mm``；
    它同时决定 f/#（f/(2·r)）与进入谱仪的光通量。
    """
    rng = np.random.default_rng(seed)
    sn = _unit(lay.d_in1)                       # 狭缝法线（指向 M1）
    ex = _unit(np.cross(_Y, sn))                # 色散方向
    w = float(design.slit_width_mm)
    h = float(design.slit_height_mm)

    u = (rng.random(n_slit) - 0.5) * w
    v = (rng.random(n_slit) - 0.5) * h
    slit_pts = lay.slit[None, :] + u[:, None] * ex[None, :] + v[:, None] * _Y[None, :]

    r_aim = float(design.beam_radius_mm if aim_radius_mm is None else aim_radius_mm)
    aim_pts, d_area = aim_disc(lay.m1, lay.n1, r_aim, n_pupil, rng)

    o = np.repeat(slit_pts, n_pupil, axis=0)
    a = np.tile(aim_pts, (n_slit, 1))
    vec = a - o
    r2 = np.einsum("ij,ij->i", vec, vec)
    r = np.sqrt(r2)
    dirs = vec / np.maximum(r[:, None], 1e-12)

    cos_s = np.abs(dirs @ sn)
    cos_p = np.abs(dirs @ lay.n1)
    d_a_slit = (w * h) / n_slit

    geo = d_a_slit * d_area * 1.0e-6 / r2 * cos_s * cos_p
    # 单个狭缝点看到的口径立体角（sr）
    omega = float(n_pupil * d_area * 1.0e-6) * float(
        np.mean(cos_s * cos_p / (r * 1.0e-3) ** 2)
    )
    return SlitBundle(origin=o, dirs=dirs, geo=geo,
                      area_mm2=w * h, solid_angle_sr=omega)


# ---------------------------------------------------------------- 光谱仪
class Spectrometer:
    """把 :class:`CTDesign` 组装成一个可追迹、可对焦、可测色散的 3D 系统。"""

    def __init__(self, design: CTDesign, det_mm: float | None = None,
                 order: str = "sequential"):
        self.design = design
        self.order = order
        self.det_mm = float(design.det_mm if det_mm is None else det_mm) \
            if (design.det_mm is not None or det_mm is not None) else float(design.f_mm)
        self.rebuild()

    # ------------------------------------------------------------------
    def rebuild(self, det_mm: float | None = None) -> None:
        if det_mm is not None:
            self.det_mm = float(det_mm)
        self.layout = layout(self.design, det_mm=self.det_mm)
        self.elements = build_elements(self.design, self.layout)
        self.system = System3D(self.elements, order=self.order, max_bounces=8)
        self.index = {el.name: i for i, el in enumerate(self.elements)}
        self.det_index = self.index["DETECTOR"]

    def set_detector_distance(self, det_mm: float) -> None:
        self.det_mm = float(det_mm)
        p = self.layout.m2 + self.det_mm * self.layout.k_out
        _place(self.elements[self.det_index], p)
        self.layout.detector = p
        self.layout.det_mm = float(det_mm)

    # ------------------------------------------------------------------
    def trace(self, bundle: SlitBundle, wl_nm, weights: np.ndarray | None = None,
              chunk: int = 1 << 17) -> Trace3D:
        """``wl_nm`` 可为标量或逐光线的数组（后者用于把光谱采样抖动成连续谱）。"""
        w = bundle.geo if weights is None else np.asarray(weights) * bundle.geo
        wls_um = np.broadcast_to(np.asarray(wl_nm, dtype=float) * 1e-3, (len(bundle),))
        return self.system.trace(bundle.origin, bundle.dirs, wls_um,
                                 weights=w, chunk=chunk)

    # ------------------------------------------------------------------
    def paths(self, bundle: SlitBundle, wl_nm: float,
              max_rays: int | None = None) -> np.ndarray:
        """按元件顺序逼进并记录各面交点，返回 ``(n, n_elements+1, 3)``（未命中为 NaN）。"""
        n = len(bundle)
        if max_rays is not None and n > max_rays:
            idx = np.linspace(0, n - 1, int(max_rays)).astype(int)
        else:
            idx = np.arange(n)
        pos = bundle.origin[idx].copy()
        dirs = bundle.dirs[idx].copy()
        wl_um = np.full(len(idx), float(wl_nm) * 1e-3)
        out = np.full((len(idx), len(self.elements) + 1, 3), np.nan)
        out[:, 0, :] = pos
        for j, el in enumerate(self.elements):
            t = el.intersect(pos, dirs)
            ok = np.isfinite(t)
            d_new, p_new = el.interact(pos, dirs, wl_um, t)
            if el.kind != "detector":
                dirs = np.where(ok[:, None], d_new, dirs)
            pos = np.where(ok[:, None], p_new, pos)
            out[:, j + 1, :] = np.where(ok[:, None], pos, np.nan)
        return out

    # ------------------------------------------------------------------
    def autofocus(self, wl_nm: float | None = None, bundle: SlitBundle | None = None,
                  span: tuple[float, float] = (0.88, 1.12), n_scan: int = 25,
                  refine: int = 3, seed: int = 1) -> dict:
        """扫描 M2→探测器距离，使色散方向（局部 u）的谱线宽度最小。

        先粗扫 ``n_scan`` 点，再在最优点附近做 ``refine`` 轮二分细化。
        """
        wl = float(self.design.lambda_c_nm if wl_nm is None else wl_nm)
        bun = bundle if bundle is not None else build_bundle(
            self.design, self.layout, n_slit=9, n_pupil=48, seed=seed)
        f = float(self.design.f_mm)

        def evaluate(d: float) -> float:
            self.set_detector_distance(float(d))
            res = self.trace(bun, wl)
            det = res.element == self.det_index
            if det.sum() < max(8, 0.5 * len(bun)):
                return float("inf")
            uv, w = res.uv[det], res.weights[det]
            sw = float(w.sum())
            if sw <= 0:
                return float("inf")
            u = uv[:, 0]
            ubar = float(np.sum(w * u) / sw)
            return float(np.sqrt(np.sum(w * (u - ubar) ** 2) / sw))

        grid = np.linspace(span[0] * f, span[1] * f, n_scan)
        rows = [(float(d), evaluate(float(d))) for d in grid]
        ok = [r for r in rows if np.isfinite(r[1])]
        if not ok:
            raise RuntimeError("对焦扫描中没有任何光线到达探测器，请检查布局")
        best_d, best_rms = min(ok, key=lambda r: r[1])

        step = float(grid[1] - grid[0])
        for _ in range(refine):
            step *= 0.25
            local = [(float(d), evaluate(float(d)))
                     for d in (best_d - step, best_d, best_d + step)]
            cand = [r for r in local if np.isfinite(r[1])]
            if not cand:
                break
            d_try, r_try = min(cand, key=lambda r: r[1])
            if r_try < best_rms:
                best_d, best_rms = d_try, r_try

        self.set_detector_distance(best_d)
        return {"det_mm": best_d, "rms_u_mm": best_rms,
                "trace": [{"d_mm": a, "rms_u_mm": b} for a, b in rows]}

    # ------------------------------------------------------------------
    def dispersion(self, wls_nm, bundle: SlitBundle | None = None) -> dict:
        """逐波长求谱线质心，拟合 u(λ)，给出 nm/mm 与谱线宽度。"""
        bun = bundle if bundle is not None else build_bundle(
            self.design, self.layout, n_slit=9, n_pupil=64, seed=2)
        wls = np.asarray(wls_nm, dtype=float)
        rows = []
        for lam in wls:
            res = self.trace(bun, lam)
            det = res.element == self.det_index
            if det.sum() < 3:
                rows.append((float(lam), float("nan"), float("nan"), float("nan"), 0))
                continue
            uv, w = res.uv[det], res.weights[det]
            sw = float(w.sum())
            ubar = float(np.sum(w * uv[:, 0]) / sw)
            vbar = float(np.sum(w * uv[:, 1]) / sw)
            rms_u = float(np.sqrt(np.sum(w * (uv[:, 0] - ubar) ** 2) / sw))
            rows.append((float(lam), ubar, vbar, rms_u, int(det.sum())))
        good = np.array([(r[0], r[1]) for r in rows if np.isfinite(r[1])])
        if good.shape[0] >= 2:
            slope, intercept = np.polyfit(good[:, 1], good[:, 0], 1)   # λ = a*u + b
            nm_per_mm = float(slope)
            r2 = float(np.corrcoef(good[:, 1], good[:, 0])[0, 1] ** 2)
        else:
            nm_per_mm, intercept, r2 = float("nan"), float("nan"), float("nan")
        return {
            "rows": [
                {"lambda_nm": r[0], "u_mm": r[1], "v_mm": r[2],
                 "rms_u_mm": r[3], "n_hit": r[4]} for r in rows
            ],
            "nm_per_mm": nm_per_mm,
            "intercept_nm": float(intercept),
            "r2": r2,
        }

    # ------------------------------------------------------------------
    def reciprocity(self, wl_nm: float, u_mm: float, v_mm: float = 0.0,
                    grid: int = 1) -> dict:
        """反向追迹自检：从焦面 (u, v) 沿 ``-k_out`` 退回，应当回到狭缝。

        反射与光栅衍射都对时间反演不变（光栅的切向动量增量 ``m*lam/d*g`` 与
        传播方向无关，所以级次与光栅矢量都不用变号）。能落回狭缝说明两个镜面
        姿态、光栅符号约定与焦面坐标系全部自洽。
        """
        import copy

        els = copy.deepcopy(self.elements)
        rev = System3D([els[self.index["M2"]], els[self.index["GRATING"]],
                        els[self.index["M1"]]], order="sequential", strict=True)

        det = els[self.det_index]
        off = np.linspace(-0.5, 0.5, grid) * (1.0 if grid > 1 else 0.0)
        uu, vv = np.meshgrid(u_mm + off, v_mm + off)
        loc = np.stack([uu.ravel(), vv.ravel(), np.zeros(uu.size)], axis=1)
        origin = loc @ det.matrix.T + det.origin
        dirs = np.broadcast_to(-self.layout.k_out, origin.shape)

        res = rev.trace(origin, dirs, np.full(origin.shape[0], float(wl_nm) * 1e-3))
        # 最后一次交互停在 M1 面上，还需沿出射方向推到狭缝平面再比较
        n_slit = self.layout.d_in1
        denom = res.directions @ n_slit
        with np.errstate(divide="ignore", invalid="ignore"):
            t_slit = ((self.layout.slit - res.hit) @ n_slit) / denom
        land = res.hit + np.where(np.isfinite(t_slit), t_slit, 0.0)[:, None] * res.directions
        err = np.linalg.norm(land - self.layout.slit, axis=1)
        ok = (res.n_bounce >= 3) & np.isfinite(t_slit)   # 三次交互都命中才算走完全程
        return {"lambda_nm": float(wl_nm), "u_mm": float(u_mm),
                "max_error_mm": float(np.max(err[ok])) if ok.any() else float("nan"),
                "mean_error_mm": float(np.mean(err[ok])) if ok.any() else float("nan"),
                "landed_mm": land[ok].tolist(), "n": int(ok.sum())}

    # ------------------------------------------------------------------
    def diagnose(self, wl_nm: float | None = None, bundle: SlitBundle | None = None) -> dict:
        """逐元件命中率 + M1 准直误差（用于自检与 summary）。"""
        wl = float(self.design.lambda_c_nm if wl_nm is None else wl_nm)
        bun = bundle if bundle is not None else build_bundle(
            self.design, self.layout, n_slit=6, n_pupil=40, seed=3)
        n = len(bun)
        pos, dirs = bun.origin.copy(), bun.dirs.copy()
        wl_um = np.full(n, wl * 1e-3)
        alive = np.ones(n, bool)
        stages = []
        coll_err = None
        for el in self.elements:
            t = el.intersect(pos, dirs)
            ok = np.isfinite(t) & alive
            stages.append({"element": el.name, "hit": int(ok.sum()), "of": int(alive.sum())})
            if el.name == "M1":
                d_new, p_new = el.interact(pos, dirs, wl_um, t)
                ang = np.degrees(np.arccos(np.clip(np.abs(d_new @ self.layout.k_i), -1, 1)))
                coll_err = float(np.nanmax(ang[ok])) if ok.any() else float("nan")
                pos = np.where(ok[:, None], p_new, pos)
                dirs = np.where(ok[:, None], d_new, dirs)
            elif el.kind != "detector":
                d_new, p_new = el.interact(pos, dirs, wl_um, t)
                pos = np.where(ok[:, None], p_new, pos)
                dirs = np.where(ok[:, None], d_new, dirs)
            alive &= ok
        return {"stages": stages, "collimation_max_deg": coll_err,
                "n_rays": n, "n_through": int(alive.sum())}

    # ------------------------------------------------------------------
    def summary(self) -> dict:
        d = self.design
        return {
            "design": d.to_dict(),
            "layout": self.layout.as_dict(),
            "order": self.order,
            "mirror_focal_mm": d.f_mm,
            "f_number": d.f_mm / max(2.0 * d.beam_radius_mm, 1e-9),
        }