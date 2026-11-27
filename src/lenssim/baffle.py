"""遮挡屏（遮光罩 / 挡板）的几何定义与拦截判定。

三种形式（都按"不透明、无反射"处理）：
  * annulus : z=z 平面上、半径落在 (r_inner, r_outer) 之间的不透明板 —— 板中间留孔
  * disc    : 圆盘挡板，等价于 r_inner=0 的 annulus（挡住 r < r_outer 的光）
  * tube    : 镜筒/遮光罩，内半径 r_inner 的圆柱面，轴向覆盖 z_start..z_end

判定接口统一为 `blocks_segment(pos, dirs, length)`：
  pos/dirs 可以是 (N,3) 或 (m,n,3)，内部用省略号广播，方便顺序追迹与直射光解析式共用。
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

_INF = float("inf")


@dataclass
class Baffle:
    kind: str = "annulus"          # annulus | disc | tube
    name: str = ""
    z: float | None = None         # annulus / disc 的平面位置（mm，相对首面顶点）
    r_inner: float = 0.0           # 通光半径（小于它的光通过）
    r_outer: float = _INF          # 板的外径（大于它的光从板外绕过）
    z_start: float | None = None   # tube 的轴向范围
    z_end: float | None = None

    # ------------------------------------------------------------------ 展示
    def describe(self) -> str:
        if self.kind == "tube":
            return (f"tube '{self.name}': z∈[{self.z_start:g}, {self.z_end:g}] mm, "
                    f"内半径 {self.r_inner:g} mm")
        rout = "∞" if not np.isfinite(self.r_outer) else f"{self.r_outer:g}"
        return (f"{self.kind} '{self.name}': z={self.z:g} mm, "
                f"通光 r<{self.r_inner:g} mm, 外径 {rout} mm")

    def to_dict(self) -> dict:
        d = {"kind": self.kind, "name": self.name, "r_inner": self.r_inner}
        if np.isfinite(self.r_outer):
            d["r_outer"] = self.r_outer
        if self.kind == "tube":
            d.update(z_start=self.z_start, z_end=self.z_end)
        else:
            d["z"] = self.z
        return d

    # ------------------------------------------------------------------ 判定
    def blocks_segment(self, pos, dirs, length) -> np.ndarray:
        """给定线段（起点 pos、单位方向 dirs、长度 length），返回是否被挡住。

        pos/dirs 形状 (..., 3)，length 形状 (...)。
        """
        pos = np.asarray(pos, dtype=float)
        dirs = np.asarray(dirs, dtype=float)
        length = np.asarray(length, dtype=float)
        if self.kind == "tube":
            return self._blocks_tube(pos, dirs, length)
        return self._blocks_plane(pos, dirs, length)

    def _blocks_plane(self, pos, dirs, length) -> np.ndarray:
        if self.z is None:
            return np.zeros(np.shape(length), dtype=bool)
        dz = dirs[..., 2]
        with np.errstate(divide="ignore", invalid="ignore"):
            t = (self.z - pos[..., 2]) / dz
        ok = np.isfinite(t) & (t > 1e-9) & (t <= length)
        if not np.any(ok):
            return ok
        r = np.hypot(pos[..., 0] + t * dirs[..., 0], pos[..., 1] + t * dirs[..., 1])
        hit = ok & (r > self.r_inner) & (r < self.r_outer)
        return hit

    def _blocks_tube(self, pos, dirs, length) -> np.ndarray:
        radius = float(self.r_inner)
        if radius <= 0 or self.z_start is None or self.z_end is None:
            return np.zeros(np.shape(length), dtype=bool)
        px, py = pos[..., 0], pos[..., 1]
        dx, dy = dirs[..., 0], dirs[..., 1]
        a = dx * dx + dy * dy
        b = 2.0 * (px * dx + py * dy)
        c = px * px + py * py - radius * radius
        disc = b * b - 4.0 * a * c
        blocked = np.zeros(np.shape(length), dtype=bool)
        good = (disc > 0) & (a > 1e-14)
        if not np.any(good):
            return blocked
        sq = np.sqrt(np.maximum(disc, 0.0))
        for sign in (-1.0, 1.0):
            t = (-b + sign * sq) / (2.0 * a)
            z_cross = pos[..., 2] + t * dirs[..., 2]
            blocked |= (good & (t > 1e-9) & (t <= length)
                        & (z_cross >= self.z_start) & (z_cross <= self.z_end))
        return blocked


def build_baffle(spec: dict, *, front_aperture: float | None = None,
                 image_z: float | None = None) -> Baffle:
    """从配置字典建一个挡板；支持 r_inner/z 写 'auto'。

    front_aperture: 用于 r_inner=auto（取前组通光口径）
    image_z        : 用于 z=auto（取镜头像面位置）
    """

    def _auto(val, fallback, what):
        if isinstance(val, str) and val.strip().lower() == "auto":
            if fallback is None:
                raise ValueError(f"挡板 '{spec.get('name', '')}' 的 {what} 写了 auto，但没有可用的默认值")
            return float(fallback)
        if val is None:
            return float(fallback) if fallback is not None else val
        return float(val)

    kind = str(spec.get("type", spec.get("kind", "annulus"))).strip().lower()
    if kind == "disk":
        kind = "disc"
    name = str(spec.get("name", kind))
    if kind == "tube":
        return Baffle(
            kind="tube", name=name,
            r_inner=_auto(spec.get("r_inner"), None, "r_inner"),
            r_outer=float(spec.get("r_outer", _INF)),
            z_start=_auto(spec.get("z_start"), None, "z_start"),
            z_end=_auto(spec.get("z_end"), None, "z_end"),
        )

    # annulus/disc 的通光半径：显式给定 > auto(前组口径) > 0
    if "r_inner" in spec:
        r_inner = _auto(spec["r_inner"], front_aperture, "r_inner")
    elif kind == "annulus" and front_aperture is not None:
        r_inner = float(front_aperture)
    else:
        r_inner = 0.0
    return Baffle(
        kind=kind, name=name,
        z=_auto(spec.get("z"), image_z, "z"),
        r_inner=r_inner,
        r_outer=float(spec.get("r_outer", _INF)),
    )