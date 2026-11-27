"""光学系统描述：面序列 / 近轴量 / 入瞳 / 自动对焦。

坐标约定：
  * z 轴为光轴，光沿 +z 传播；
  * 第一个面的顶点在 z = 0，物面在 z = -object_distance；
  * 每个面后的介质由 `glass` 给出（air/真空写 'air'）；
  * 长度单位 mm，波长单位 nm。
"""

from __future__ import annotations

import copy
import json
import math
from dataclasses import dataclass, field
from pathlib import Path
from typing import Iterable

import numpy as np

from . import glass


@dataclass
class Surface:
    """一个旋转对称的球面/平面。

    radius       曲率半径（mm），None 或 inf 表示平面
    thickness    到下一个面的轴向距离（mm）
    glass        该面之后的介质
    semi_aperture 有效半口径（mm），超过即被遮挡（渐晕）
    is_stop      是否为孔径光阑
    is_image     是否为像面（最后一个面）
    comment      备注
    """

    radius: float | None
    thickness: float
    glass: str = "air"
    semi_aperture: float = 1.0e4
    is_stop: bool = False
    is_image: bool = False
    comment: str = ""

    @property
    def curvature(self) -> float:
        if self.radius is None or not np.isfinite(self.radius):
            return 0.0
        return 1.0 / float(self.radius)

    @property
    def is_plane(self) -> bool:
        return self.radius is None or not np.isfinite(self.radius)

    def to_dict(self) -> dict:
        return {
            "radius": None if self.is_plane else float(self.radius),
            "thickness": float(self.thickness),
            "glass": self.glass,
            "semi_aperture": float(self.semi_aperture),
            "is_stop": bool(self.is_stop),
            "is_image": bool(self.is_image),
            "comment": self.comment,
        }

    @classmethod
    def from_dict(cls, d: dict) -> "Surface":
        return cls(
            radius=d.get("radius"),
            thickness=float(d.get("thickness", 0.0)),
            glass=d.get("glass", "air"),
            semi_aperture=float(d.get("semi_aperture", 1.0e4)),
            is_stop=bool(d.get("is_stop", False)),
            is_image=bool(d.get("is_image", False)),
            comment=d.get("comment", ""),
        )


class LensSystem:
    """顺序光学系统。最后一个面必须是像面（is_image=True）。"""

    def __init__(self, surfaces: Iterable[Surface], name: str = "", source: str = "", meta: dict | None = None):
        self.surfaces: list[Surface] = list(surfaces)
        if not self.surfaces[-1].is_image:
            raise ValueError("最后一个面必须是像面（is_image=True）")
        self.name = name
        self.source = source
        self.meta = dict(meta or {})
        self._z = np.concatenate(([0.0], np.cumsum([s.thickness for s in self.surfaces[:-1]])))

    # ---------------------------------------------------------------- 基本信息
    @property
    def z(self) -> np.ndarray:
        """各面顶点的 z 坐标（mm）。"""
        return self._z

    @property
    def n_surfaces(self) -> int:
        return len(self.surfaces)

    @property
    def stop_index(self) -> int:
        for i, s in enumerate(self.surfaces):
            if s.is_stop:
                return i
        raise ValueError("系统没有标记孔径光阑")

    @property
    def image_distance(self) -> float:
        """最后一个镜面顶点到像面的距离（mm）。

        约定：每个面的 thickness 是"到下一个面的距离"，因此像距存放在
        **倒数第二个面（最后一个镜面）** 的 thickness 上，像面自身的 thickness 无用。
        """
        return float(self.surfaces[-2].thickness)

    @image_distance.setter
    def image_distance(self, value: float):
        self.surfaces[-2].thickness = float(value)
        self._z = np.concatenate(
            ([0.0], np.cumsum([s.thickness for s in self.surfaces[:-1]]))
        )

    @property
    def total_track(self) -> float:
        """首面顶点到像面的总长。"""
        return float(self.z[-1])

    def index_after(self, i: int, wl_nm) -> np.ndarray:
        """第 i 个面之后的折射率。"""
        return glass.index(self.surfaces[i].glass, wl_nm)

    def index_before(self, i: int, wl_nm) -> np.ndarray:
        if i == 0:
            return np.ones(np.shape(np.asarray(wl_nm, dtype=float)))
        return self.index_after(i - 1, wl_nm)

    # ---------------------------------------------------------------- 序列化
    @classmethod
    def from_dict(cls, d: dict) -> "LensSystem":
        return cls(
            [Surface.from_dict(s) for s in d["surfaces"]],
            name=d.get("name", ""),
            source=d.get("source", ""),
            meta={k: v for k, v in d.items() if k not in ("surfaces",)},
        )

    @classmethod
    def from_json(cls, path: str | Path) -> "LensSystem":
        with open(path, "r", encoding="utf-8") as fh:
            return cls.from_dict(json.load(fh))

    @classmethod
    def from_file(cls, path: str | Path, **kwargs) -> "LensSystem":
        """按后缀读入镜头模型：``.zmx``（Zemax）/ ``.seq``、``.len``（CODE V）/ ``.json``。

        额外参数透传给 :func:`lenssim.fileio.read_lens`，例如
        ``LensSystem.from_file("a.zmx", strict=False, glass_map={"SK16": "N-SK16"})``。
        """
        from .fileio import read_lens

        return read_lens(path, **kwargs)

    def save(self, path: str | Path, **kwargs) -> Path:
        """导出模型（``.zmx`` / ``.seq`` / ``.json``），便于拿回原生软件复核。"""
        from .fileio import write_lens

        return write_lens(self, path, **kwargs)

    def to_dict(self) -> dict:
        d = dict(self.meta)
        d.update(
            {
                "name": self.name,
                "source": self.source,
                "units": "mm",
                "surfaces": [s.to_dict() for s in self.surfaces],
            }
        )
        return d

    def copy(self) -> "LensSystem":
        return copy.deepcopy(self)

    # ---------------------------------------------------------------- 近轴
    def paraxial_ray(
        self,
        wl_nm: float,
        y0: float,
        u0: float,
        object_distance: float | None,
        n_start: float = 1.0,
    ):
        """从物面出发的 y-ν 近轴追迹。

        返回 (ys, nus, ns)：
            ys[i]  第 i 个面处的近轴高度
            nus[i] 第 i 个面折射之后的约化角 n*u
            ns[i]  第 i 个面之后的折射率
        """
        n = float(n_start)
        y = float(y0)
        nu = float(u0) * n
        z = -float(object_distance) if object_distance is not None else -np.inf
        ys, nus, ns = [], [], []
        for i, s in enumerate(self.surfaces):
            t = self.z[i] - z
            if np.isfinite(t):
                y = y + (nu / n) * t
            n_after = float(self.index_after(i, wl_nm))
            nu = nu - y * (n_after - n) * s.curvature
            n = n_after
            z = self.z[i]
            ys.append(y)
            nus.append(nu)
            ns.append(n)
        return np.array(ys), np.array(nus), np.array(ns)

    def efl(self, wl_nm: float) -> float:
        """有效焦距（平行光入射）。"""
        ys, nus, ns = self.paraxial_ray(wl_nm, 1.0, 0.0, None)
        u_final = nus[-1] / ns[-1]
        return float(-ys[0] / u_final)

    def bfd(self, wl_nm: float) -> float:
        """最后一个镜面顶点到近轴焦点的距离。"""
        ys, nus, ns = self.paraxial_ray(wl_nm, 1.0, 0.0, None)
        i_last_lens = len(self.surfaces) - 2
        u = nus[i_last_lens] / ns[i_last_lens]
        return float(-ys[i_last_lens] / u)

    def ffl(self, wl_nm: float) -> float:
        """前焦点 z 坐标（相对第一面顶点；前焦点在左侧时为负）。

        判据：从光轴物点发出的光线出射后与轴平行（u'=0），求此时的物距 d。
        射线的**角度**按"第一面高度固定为 y1"反算（u = y1/d）而不是固定 u=1——
        否则对 f=0.66 mm 这类微型镜头 u=1 就是 45° 光线，近轴近似失效、求根区间全是垃圾。
        """
        from scipy.optimize import brentq

        y1 = 0.05   # 第一面处的高度（mm），小到近轴近似成立，又远大于浮点噪声

        def final_angle(d: float) -> float:
            u = y1 / max(d, 1e-12)
            _, nus, ns = self.paraxial_ray(wl_nm, 0.0, u, d)
            return float(nus[-1] / ns[-1])

        f_abs = abs(float(self.efl(wl_nm))) or 1.0
        grid = np.concatenate([np.linspace(0.05 * f_abs, 5.0 * f_abs, 200),
                               np.geomspace(5.0 * f_abs, 1.0e3 * f_abs, 60)])
        vals = np.array([final_angle(d) for d in grid], dtype=float)
        sign = np.sign(vals)
        cross = np.where((sign[:-1] * sign[1:] < 0) & np.isfinite(vals[:-1]) & np.isfinite(vals[1:]))[0]
        if cross.size == 0:
            return float("nan")
        k = cross[np.argmin(np.abs(grid[cross] - f_abs))]
        d = brentq(final_angle, grid[k], grid[k + 1], xtol=1e-13, rtol=1e-14, maxiter=300)
        return float(-d)

    def principal_planes(self, wl_nm: float) -> tuple[float, float]:
        """主面位置 (z_P1, z_P2)，相对第一面顶点（向像方位移为正）。"""
        f = self.efl(wl_nm)
        return float(self.ffl(wl_nm) + f), float(self.z[-2] + self.bfd(wl_nm) - f)

    def paraxial_image_distance(self, wl_nm: float, object_distance: float) -> float:
        """给定物距时，最后一个镜面到近轴像面的距离。"""
        ys, nus, ns = self.paraxial_ray(wl_nm, 0.0, 1.0, object_distance)
        i_last_lens = len(self.surfaces) - 2
        u = nus[i_last_lens] / ns[i_last_lens]
        return float(-ys[i_last_lens] / u)

    def entrance_pupil(self, wl_nm: float, object_distance: float) -> tuple[float, float]:
        """孔径光阑经前组所成的像（入瞳）。

        返回 (z_ep, r_ep)，z_ep 为相对第一面顶点的 z 坐标（通常为负）。
        """
        si = self.stop_index
        r_stop = self.surfaces[si].semi_aperture
        ys_u, _, _ = self.paraxial_ray(wl_nm, 0.0, 1.0, object_distance)  # 轴上物点发出
        ys_y, _, _ = self.paraxial_ray(wl_nm, 1.0, 0.0, object_distance)  # 平行光
        a0 = ys_y[si]
        b0 = ys_u[si]
        t_ep_to_object = -b0 / a0  # 物面到入瞳面的距离
        d_ep = float(object_distance) + t_ep_to_object
        r_ep = abs(r_stop / a0)
        return -d_ep, r_ep

    def _paraxial_from(self, i_start: int, y0: float, u0: float, wl_nm: float):
        """从第 i_start 面（折射之后）的平面出发，追迹到最后一个面。

        返回 (ys, us, ns)，均对应第 i_start+1 ... 最后一个面。
        """
        n = float(self.index_after(i_start, wl_nm))
        nu = float(u0) * n
        y = float(y0)
        z = self.z[i_start]
        ys, us, ns = [], [], []
        for j in range(i_start + 1, len(self.surfaces)):
            y = y + (nu / n) * (self.z[j] - z)
            n_after = float(self.index_after(j, wl_nm))
            nu = nu - y * (n_after - n) * self.surfaces[j].curvature
            n, z = n_after, self.z[j]
            ys.append(y)
            us.append(nu / n)
            ns.append(n)
        return np.array(ys), np.array(us), np.array(ns)

    def exit_pupil(self, wl_nm: float) -> tuple[float, float]:
        """孔径光阑经后组所成的像（出瞳）。返回 (z_xp, r_xp)。

        用两条近轴光线：轴上光线定位像面，平行光线定尺寸。
        """
        si = self.stop_index
        r_stop = float(self.surfaces[si].semi_aperture)
        ys_u, us_u, _ = self._paraxial_from(si, 0.0, 1.0, wl_nm)
        ys_y, us_y, _ = self._paraxial_from(si, r_stop, 0.0, wl_nm)
        if len(ys_u) < 2:
            # 光阑本身就是最后一个镜面（导入的外部文件里很常见）：出瞳即光阑本身
            return float(self.z[si]), float(abs(r_stop))
        # 用最后一个镜面（不含像面）作为参考
        y_last, u_last = ys_u[-2], us_u[-2]
        z_last = self.z[-2]
        t = -y_last / u_last
        z_xp = float(z_last + t)
        # 边缘光线在该平面上的高度 = 出瞳半径
        y_edge = ys_y[-2] + us_y[-2] * t
        return z_xp, float(abs(y_edge))

    def paraxial_data(self, wl_nm: float, object_distance: float) -> dict:
        """汇总常用近轴参数。"""
        efl = self.efl(wl_nm)
        z_ep, r_ep = self.entrance_pupil(wl_nm, object_distance)
        # 平行光入射时的入瞳半径 -> 无限远共轭下的 F/#
        ys_u_inf, _, _ = self.paraxial_ray(wl_nm, 0.0, 1.0, None)
        ys_y_inf, _, _ = self.paraxial_ray(wl_nm, 1.0, 0.0, None)
        si = self.stop_index
        r_ep_inf = abs(self.surfaces[si].semi_aperture / ys_y_inf[si])
        t_img_parax = self.paraxial_image_distance(wl_nm, object_distance)
        # 物方孔径角（从轴上物点看入瞳边缘）
        u_obj = math.atan2(r_ep, abs(object_distance + z_ep)) if object_distance > 0 else 0.0
        magnification = self.paraxial_magnification(wl_nm, object_distance)
        # 近轴像方孔径角：边缘光线在像方的斜率，约等于物方孔径角 / |m|
        na_img = math.sin(u_obj) / abs(magnification) if magnification else float("nan")
        pp1, pp2 = self.principal_planes(wl_nm)
        z_xp, r_xp = self.exit_pupil(wl_nm)
        return {
            "efl": efl,
            "bfd": self.bfd(wl_nm),
            "ffl": self.ffl(wl_nm),
            "pp1": pp1,
            "pp2": pp2,
            "f_number_inf": efl / (2.0 * r_ep_inf),
            "epd_inf": 2.0 * r_ep_inf,
            "ep_z": z_ep,
            "ep_radius": r_ep,
            "xp_z": z_xp,
            "xp_radius": r_xp,
            "f_number_working": 1.0 / (2.0 * na_img) if na_img else float("nan"),
            "na_image_paraxial": na_img,
            "na_object": math.sin(u_obj),
            "image_distance_paraxial": t_img_parax,
            "magnification": magnification,
        }

    def paraxial_magnification(self, wl_nm: float, object_distance: float) -> float:
        """近轴横向放大率 m = y'/y。

        以物面高度 1、斜率 0 的近轴光线追迹到近轴像面；在该共轭面上
        y_img 与初始斜率无关，故 y_img 即放大率。
        """
        ys, nus, ns = self.paraxial_ray(wl_nm, 1.0, 0.0, object_distance)
        y_last, u_last = ys[-2], nus[-2] / ns[-2]
        t_img = self.paraxial_image_distance(wl_nm, object_distance)
        return float(y_last + u_last * t_img)

    # ---------------------------------------------------------------- 自动对焦
    def solve_image_distance(
        self,
        wl_nm: float,
        object_distance: float,
        refine: bool = True,
        n_rays: int = 128,
        seed: int = 12345,
    ) -> dict:
        """给定物距，求使轴上视场弥散斑 RMS 半径最小的像距。"""
        t_parax = self.paraxial_image_distance(wl_nm, object_distance)
        self.image_distance = t_parax
        info = {"image_distance_paraxial": t_parax, "image_distance_best": t_parax}
        if not refine:
            return info

        from scipy.optimize import minimize_scalar

        rng = np.random.default_rng(seed)
        z_ep, r_ep = self.entrance_pupil(wl_nm, object_distance)
        r = r_ep * np.sqrt(rng.random(n_rays))
        a = 2.0 * np.pi * rng.random(n_rays)
        aim = np.stack([r * np.cos(a), r * np.sin(a), np.full(n_rays, z_ep)], axis=1)
        origin = np.array([[0.0, 0.0, -float(object_distance)]])
        dirs = aim - origin
        dirs /= np.linalg.norm(dirs, axis=1, keepdims=True)

        from .tracer import trace

        def rms_radius(t: float) -> float:
            sys_t = self.copy()
            sys_t.image_distance = float(t)
            res = trace(sys_t, np.repeat(origin, n_rays, axis=0), dirs, wl_nm, chunk=1 << 22)
            h = res.hit[res.alive]
            if h.shape[0] < n_rays * 0.5:
                return 1e9
            r2 = h[:, 0] ** 2 + h[:, 1] ** 2
            return float(np.sqrt(np.mean(r2)))

        # 对近轴焦距附近做一维搜索（像距可达 100 mm，搜索窗取 ±2 mm 足够）
        res = minimize_scalar(
            rms_radius,
            bounds=(t_parax - 2.0, t_parax + 2.0),
            method="bounded",
            options={"xatol": 1e-4},
        )
        self.image_distance = float(res.x)
        info["image_distance_best"] = float(res.x)
        info["focus_shift"] = float(res.x - t_parax)
        info["rms_radius_um"] = rms_radius(res.x) * 1e3
        return info

    # ---------------------------------------------------------------- 光阑调整
    def set_stop_semi_aperture(self, r: float) -> None:
        self.surfaces[self.stop_index].semi_aperture = float(r)

    def scale_stop_to_na(self, wl_nm: float, object_distance: float, na_target: float) -> float:
        """把光阑半口径缩放到使像方 NA 等于 na_target（用真实边缘光线迭代）。"""
        from .tracer import TraceSystem  # 局部导入避免循环

        si = self.stop_index
        r = self.surfaces[si].semi_aperture
        for _ in range(12):
            z_ep, r_ep = self.entrance_pupil(wl_nm, object_distance)
            tr = TraceSystem(self)
            na = tr.image_space_na(wl_nm, object_distance, r_aim=r_ep)
            if not np.isfinite(na) or na <= 0:
                raise RuntimeError("无法求得像方 NA，请检查系统/光阑")
            if abs(na / na_target - 1.0) < 1e-4:
                break
            r *= na_target / na
            self.set_stop_semi_aperture(r)
        return r

    # ---------------------------------------------------------------- 展示
    def describe(self, wl_nm: float, object_distance: float) -> str:
        lines = [f"系统: {self.name}", f"来源: {self.source}", ""]
        header = f"{'#':>2} {'R(mm)':>12} {'t(mm)':>10} {'玻璃':>8} {'半口径':>8}  备注"
        lines.append(header)
        lines.append("-" * len(header))
        for i, s in enumerate(self.surfaces):
            r = "   inf" if s.is_plane else f"{s.radius:12.5f}"
            flags = []
            if s.is_stop:
                flags.append("STOP")
            if s.is_image:
                flags.append("IMA")
            lines.append(
                f"{i:>2} {r} {s.thickness:10.5f} {s.glass:>8} {s.semi_aperture:8.3f}  "
                f"{s.comment} {' '.join(flags)}"
            )
        d = self.paraxial_data(wl_nm, object_distance)
        lines += [
            "",
            f"近轴量（λ={wl_nm:.1f} nm, 物距={object_distance:.1f} mm）:",
            f"  EFL           = {d['efl']:.4f} mm",
            f"  BFD           = {d['bfd']:.4f} mm",
            f"  无限远 F/#     = {d['f_number_inf']:.4f}  (EPD={d['epd_inf']:.4f} mm)",
            f"  入瞳 z / 半径  = {d['ep_z']:.4f} mm / {d['ep_radius']:.4f} mm",
            f"  物方 NA        = {d['na_object']:.5f}",
            f"  近轴像距       = {d['image_distance_paraxial']:.4f} mm",
            f"  近轴放大率     = {d['magnification']:.5f}",
        ]
        return "\n".join(lines)