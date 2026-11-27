"""光谱（功率谱 SPD）：光线逐条抽样波长，色散随光线一起传播。

支持的写法（CLI 参数）：
    mono:550           单色 550 nm（默认，验证用）
    fdc                三线光谱 F/d/C（486.13/587.56/656.27 nm，等权）
    planck:2856        色温 2856 K 的黑体（近似标准光源 A）
    file:data/spectra/xxx.csv  两列 CSV：波长(nm), 相对功率
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import numpy as np


def _planck_weights(wls_nm: np.ndarray, temp_k: float) -> np.ndarray:
    h = 6.62607015e-34
    c = 2.99792458e8
    kb = 1.380649e-23
    lam = wls_nm * 1e-9
    return lam ** -5 / (np.exp(h * c / (lam * kb * temp_k)) - 1.0)


@dataclass
class Spectrum:
    """离散功率谱，权重已归一化为 1。"""

    wls_nm: np.ndarray
    weights: np.ndarray

    def __post_init__(self):
        self.wls_nm = np.atleast_1d(np.asarray(self.wls_nm, dtype=float))
        self.weights = np.atleast_1d(np.asarray(self.weights, dtype=float))
        if self.wls_nm.shape != self.weights.shape:
            raise ValueError("波长与权重长度不一致")
        if np.any(self.weights < 0):
            raise ValueError("SPD 权重不能为负")
        total = self.weights.sum()
        if total <= 0:
            raise ValueError("SPD 总功率必须为正")
        self.weights = self.weights / total

    # ---------------------------------------------------------------- 构造
    @classmethod
    def mono(cls, wl_nm: float = 550.0) -> "Spectrum":
        return cls([float(wl_nm)], [1.0])

    @classmethod
    def fdc(cls) -> "Spectrum":
        return cls([486.1327, 587.5618, 656.2725], [1.0, 1.0, 1.0])

    @classmethod
    def planck(cls, temp_k: float = 2856.0, wl_range=(400.0, 700.0), n: int = 61) -> "Spectrum":
        wls = np.linspace(wl_range[0], wl_range[1], n)
        return cls(wls, _planck_weights(wls, temp_k))

    @classmethod
    def from_file(cls, path: str | Path) -> "Spectrum":
        data = np.loadtxt(path, delimiter=",", comments="#")
        if data.ndim != 2 or data.shape[1] < 2:
            raise ValueError(f"SPD 文件 {path} 需要两列：波长(nm), 相对功率")
        return cls(data[:, 0], data[:, 1])

    @classmethod
    def parse(cls, spec: str) -> "Spectrum":
        spec = (spec or "mono:550").strip()
        low = spec.lower()
        if low.startswith("mono:"):
            return cls.mono(float(spec.split(":", 1)[1]))
        if low == "fdc":
            return cls.fdc()
        if low.startswith("planck:"):
            return cls.planck(float(spec.split(":", 1)[1]))
        if low.startswith("file:"):
            return cls.from_file(spec.split(":", 1)[1])
        raise ValueError(f"无法解析光谱描述 '{spec}'")

    # ---------------------------------------------------------------- 使用
    @property
    def is_monochromatic(self) -> bool:
        return self.wls_nm.size == 1

    @property
    def centroid_nm(self) -> float:
        return float(np.sum(self.wls_nm * self.weights))

    def sample(self, n: int, rng: np.random.Generator) -> np.ndarray:
        """按权重抽样 n 条光线的波长。"""
        idx = rng.choice(self.wls_nm.size, size=n, p=self.weights)
        return self.wls_nm[idx]

    def describe(self) -> str:
        if self.is_monochromatic:
            return f"单色 {self.wls_nm[0]:.1f} nm"
        return (
            f"{self.wls_nm.size} 个波长，{self.wls_nm[0]:.1f}–{self.wls_nm[-1]:.1f} nm，"
            f"质心 {self.centroid_nm:.1f} nm"
        )