"""探测器：把到达像面的光线按功率权重分箱，得到辐照度分布。"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np


@dataclass
class Detector:
    """矩形像面，均匀分箱。x_limits/y_limits 单位 mm，bin_size 单位 mm。"""

    x_limits: tuple[float, float]
    y_limits: tuple[float, float]
    bin_size: float

    def __post_init__(self):
        nx = max(1, int(round((self.x_limits[1] - self.x_limits[0]) / self.bin_size)))
        ny = max(1, int(round((self.y_limits[1] - self.y_limits[0]) / self.bin_size)))
        self.edges_x = np.linspace(self.x_limits[0], self.x_limits[1], nx + 1)
        self.edges_y = np.linspace(self.y_limits[0], self.y_limits[1], ny + 1)
        # 实际像元尺寸可能因取整而偏离 bin_size，一律以边缘数组为准
        self.dx = float((self.x_limits[1] - self.x_limits[0]) / nx)
        self.dy = float((self.y_limits[1] - self.y_limits[0]) / ny)
        self.bin_area = self.dx * self.dy
        self.power = np.zeros((ny, nx), dtype=float)
        self.counts = np.zeros((ny, nx), dtype=float)
        # 分波长通道（多色光时才有内容；键为波长 nm）
        self.channel_power: dict[float, np.ndarray] = {}

    # ------------------------------------------------------------------ 统计
    @property
    def centers_x(self) -> np.ndarray:
        return 0.5 * (self.edges_x[:-1] + self.edges_x[1:])

    @property
    def centers_y(self) -> np.ndarray:
        return 0.5 * (self.edges_y[:-1] + self.edges_y[1:])

    def accumulate(self, x: np.ndarray, y: np.ndarray, weights: np.ndarray, wl_nm=None) -> None:
        """累加一批（已到达像面的）光线。给了 wl_nm 时同时累加分波长通道。

        用 bincount 直方（O(N)，比 histogram2d 快数倍），大光线数下差别很明显。
        """
        if x.size == 0:
            return
        nx = self.edges_x.size - 1
        ny = self.edges_y.size - 1
        x0, y0 = self.edges_x[0], self.edges_y[0]
        ix = np.floor((x - x0) / self.dx).astype(np.int64, copy=False)
        iy = np.floor((y - y0) / self.dy).astype(np.int64, copy=False)
        inside = (ix >= 0) & (ix < nx) & (iy >= 0) & (iy < ny)
        if not np.all(inside):
            # 越界光线必须丢弃（不能 clip 到边缘像元，否则边缘会被堆爆）
            ix, iy = ix[inside], iy[inside]
            weights = weights[inside] if isinstance(weights, np.ndarray) else weights
            if wl_nm is not None:
                wl_nm = np.asarray(wl_nm, dtype=float)[inside]
        flat = iy * nx + ix
        self.power += np.bincount(flat, weights=weights, minlength=nx * ny).reshape(ny, nx)
        self.counts += np.bincount(flat, minlength=nx * ny).reshape(ny, nx)
        if wl_nm is not None:
            wl_arr = np.asarray(wl_nm, dtype=float)
            uniq = np.unique(wl_arr)
            if uniq.size > 1:
                for lam in uniq:
                    m = wl_arr == lam
                    if float(lam) not in self.channel_power:
                        self.channel_power[float(lam)] = np.zeros_like(self.power)
                    self.channel_power[float(lam)] += np.bincount(
                        flat[m], weights=weights[m], minlength=nx * ny).reshape(ny, nx)

    # ------------------------------------------------------------------ 输出
    def irradiance(self) -> np.ndarray:
        """辐照度 [W/m^2]：功率 / 分箱面积（mm^2）再换算成 m^2。"""
        return self.power / self.bin_area * 1.0e6

    def relative_illumination(self, ref=None) -> np.ndarray:
        arr = self.irradiance()
        ref = float(arr.max() if ref is None else ref)
        with np.errstate(invalid="ignore", divide="ignore"):
            return arr / ref

    def relative_noise(self) -> np.ndarray:
        """每个分箱的相对标准误（按泊松近似 1/sqrt(N)）。"""
        with np.errstate(divide="ignore", invalid="ignore"):
            return 1.0 / np.sqrt(self.counts)

    def total_power(self) -> float:
        return float(self.power.sum())

    def center_row(self) -> tuple[np.ndarray, np.ndarray]:
        """过像面中心的行剖面（沿 x）。"""
        iy = int(np.argmin(np.abs(self.centers_y)))
        return self.centers_x, self.irradiance()[iy]

    def center_column(self) -> tuple[np.ndarray, np.ndarray]:
        ix = int(np.argmin(np.abs(self.centers_x)))
        return self.centers_y, self.irradiance()[:, ix]

    def to_csv(self, path: str) -> None:
        xs, ys = self.centers_x, self.centers_y
        E = self.irradiance()
        header = "y_mm," + ",".join(f"E_x={x:.5f}mm_W_per_m2" for x in xs)
        with open(path, "w", encoding="utf-8") as fh:
            fh.write(header + "\n")
            for j, yv in enumerate(ys):
                row = ",".join(f"{v:.6e}" for v in E[j])
                fh.write(f"{yv:.5f},{row}\n")

    def to_npz(self, path: str) -> None:
        payload = dict(
            edges_x=self.edges_x,
            edges_y=self.edges_y,
            power=self.power,
            counts=self.counts,
            irradiance_W_per_m2=self.irradiance(),
        )
        for lam, arr in self.channel_power.items():
            payload[f"irradiance_{lam:.1f}nm"] = arr / bin_area_safe(self.bin_area) * 1.0e6
        np.savez(path, **payload)


def bin_area_safe(a: float) -> float:
    return a if a > 0 else 1.0