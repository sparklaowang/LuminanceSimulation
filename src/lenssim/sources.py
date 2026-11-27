"""光源模型：点光源与朗伯面光源，均采用"瞄准入瞳"的重要性抽样。

核心思想
--------
如果直接对光源做半球余弦抽样，穿过入瞳的命中率只有 (D/2d)^2 的量级（本例约 3e-4），
蒙特卡洛效率极低。这里改为在**入瞳圆盘内均匀取点**（面积均匀），再反推方向：

    dOmega = cos(theta_p) * dA_pupil / r^2

于是每条光线都代表一个真实的立体角元，命中率接近 1，且权重公式天然正确：
  * 点光源：  P_ray = I * dOmega
  * 面光源：  P_ray = L * cos(theta_s) * dA_src * dOmega
其中 cos(theta_s) 为源面法线与出射方向的夹角（朗伯体），L 为辐亮度。
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np


def _pupil_disc(rng: np.random.Generator, n: int, z_ep: float, r_ep: float, inflate: float, n_total: int | None = None):
    """在入瞳圆盘内按面积均匀取点，并返回单条光线对应的面积元。

    n_total 为整个仿真的总光线数：分块抽样时每个块只代表总量的 1/n_chunk，
    所以面积元必须用总数量算，否则总功率会被重复计入。
    """
    n_total = int(n_total or n)
    r_sample = r_ep * inflate
    r = r_sample * np.sqrt(rng.random(n))
    a = 2.0 * np.pi * rng.random(n)
    xyz = np.stack([r * np.cos(a), r * np.sin(a), np.full(n, z_ep)], axis=1)
    d_area = np.pi * r_sample * r_sample / n_total
    return xyz, d_area


@dataclass
class PointSource:
    """各向同性点光源（合焦用）。强度单位 W/sr。"""

    position: tuple[float, float, float]
    intensity: float = 1.0

    def sample(self, n: int, z_ep: float, r_ep: float, rng: np.random.Generator,
               inflate: float = 1.03, n_total: int | None = None):
        aim, d_area = _pupil_disc(rng, n, z_ep, r_ep, inflate, n_total)
        origin = np.tile(np.asarray(self.position, dtype=float), (n, 1))
        vec = aim - origin
        dist = np.linalg.norm(vec, axis=1)
        dirs = vec / dist[:, None]
        cos_p = np.abs(dirs[:, 2])
        d_omega = cos_p * d_area / dist ** 2
        weights = self.intensity * d_omega
        return origin, dirs, weights

    def emitted_power(self, z_ep: float, r_ep: float, inflate: float = 1.03) -> float:
        """光源投向该入瞳的总功率（解析值，用于能量校核）。"""
        px, py, pz = self.position
        solid = 2.0 * np.pi * (1.0 - np.cos(np.arctan2(r_ep * inflate, abs(z_ep - pz))))
        return self.intensity * solid


_AIR = None

# 角向分布预设：f(theta, phi) 是相对辐亮度的调制因子（朗伯 = 1）
#   theta：与源面法线(+z)的夹角；phi：方位角，atan2(y, x)
_PATTERN_PRESETS = {
    # 偶极：一侧亮、一侧暗（(1 + k·sinθ·cosφ)，k≤1 保证非负）
    "azimuth_dipole": lambda th, ph, k: 1.0 + k * np.sin(th) * np.cos(ph),
    # 四极：对角亮、另一对角暗
    "azimuth_quadrupole": lambda th, ph, k: 1.0 + k * np.sin(th) ** 2 * np.cos(2.0 * ph),
    # 旋转对称的非朗伯分布：f = cos^n(theta)
    "cosine_power": lambda th, ph, k: np.cos(th) ** k,
    # 椭圆-ish：两个正交方位权重不同（f = 1 + k·sin²θ·cos²φ）
    "elliptical": lambda th, ph, k: 1.0 + k * np.sin(th) ** 2 * np.cos(ph) ** 2,
}

_PATTERN_NAMESPACE_FUNCS = {
    "sin": np.sin, "cos": np.cos, "tan": np.tan, "sqrt": np.sqrt, "exp": np.exp,
    "arctan2": np.arctan2, "pi": np.pi, "abs": np.abs,
}


def _pattern_from_expr(expr: str, k: float):
    """把配置里的表达式字符串编译成 f(theta, phi)；变量：theta, phi（弧度）、k、pi。"""
    code = compile(expr, "<emission.pattern>", "eval")

    def fn(theta, phi):
        env = dict(_PATTERN_NAMESPACE_FUNCS)
        env.update(theta=theta, phi=phi, k=k)
        out = eval(code, {"__builtins__": {}}, env)  # noqa: S307 - 本地配置文件，仅暴露数学函数
        return np.clip(np.asarray(out, dtype=float), 0.0, None)

    return fn


@dataclass
class LambertianSource:
    """均匀朗伯面光源（辐亮度 L，W/(m^2 sr)）。

    shape='rect'   : size=(宽, 高)，位于 z=plane_z 的矩形（宽度沿 x）
    shape='disc'   : diameter 圆盘

    emission_na    : None = 全方向朗伯；给定时只在半角 asin(NA) 的锥内发光（辐亮度仍为 L）
    domain_radius  : 仅 emission_na 模式下生效——把抽样域限制在半径 domain_radius 的中央圆盘内。
                     用于"只有能进入镜头的源区才参与成像分量"的效率优化（域的面积元按域归一）。

    pattern        : 角向分布名（见 _PATTERN_PRESETS），令 L(θ,φ) = radiance · f(θ,φ)；
                     朗伯相当于 f ≡ 1。pattern_expr 可直接写表达式（变量 theta/phi/k/pi）。
    pattern_k      : 预设里的强度系数 k
    """

    plane_z: float
    radiance: float = 1.0
    shape: str = "rect"
    size: tuple[float, float] = (250.0, 200.0)
    diameter: float = 150.0
    emission_na: float | None = None
    domain_radius: float | None = None
    pattern: str | None = None
    pattern_k: float = 0.0
    pattern_expr: str | None = None

    # ------------------------------------------------------------------ 几何
    @property
    def area_mm2(self) -> float:
        if self.shape == "rect":
            return float(self.size[0] * self.size[1])
        return float(np.pi * (self.diameter / 2.0) ** 2)

    @property
    def area(self) -> float:
        """发光面积，单位 m^2（辐射度量用 SI，几何仍用 mm）。"""
        return self.area_mm2 * 1.0e-6

    def _sample_points(self, n: int, rng: np.random.Generator) -> np.ndarray:
        if self.domain_radius is not None:
            # 只在中央圆盘内均匀取点（用于窄发散角下的成像分量抽样）
            r = self.domain_radius * np.sqrt(rng.random(n))
            a = 2.0 * np.pi * rng.random(n)
            return np.stack([r * np.cos(a), r * np.sin(a), np.full(n, self.plane_z)], axis=1)
        if self.shape == "rect":
            w, h = self.size
            x = (rng.random(n) - 0.5) * w
            y = (rng.random(n) - 0.5) * h
        else:
            r = (self.diameter / 2.0) * np.sqrt(rng.random(n))
            a = 2.0 * np.pi * rng.random(n)
            x = r * np.cos(a)
            y = r * np.sin(a)
        return np.stack([x, y, np.full(n, self.plane_z)], axis=1)

    def contains(self, x: np.ndarray, y: np.ndarray) -> np.ndarray:
        """判断命中点是否落在源面内（逆向积分时也会用到）。"""
        if self.shape == "rect":
            w, h = self.size
            return (np.abs(x) <= w / 2.0) & (np.abs(y) <= h / 2.0)
        return (x * x + y * y) <= (self.diameter / 2.0) ** 2

    # ------------------------------------------------------------------ 角向分布
    @property
    def has_pattern(self) -> bool:
        return (self.pattern is not None) or (self.pattern_expr is not None)

    def _pattern_fn(self):
        if self.pattern_expr:
            return _pattern_from_expr(self.pattern_expr, float(self.pattern_k))
        if self.pattern:
            key = str(self.pattern).strip().lower()
            if key not in _PATTERN_PRESETS:
                raise KeyError(f"未知发光角向分布 '{self.pattern}'，可选：{sorted(_PATTERN_PRESETS)}")
            return lambda th, ph: _PATTERN_PRESETS[key](th, ph, float(self.pattern_k))
        return None

    def angular_factor(self, dirs: np.ndarray) -> np.ndarray:
        """返回 L(θ,φ)/radiance（朗伯 = 1）。dirs 为指向场景的单位方向（...,3）。

        锥形发光在锥外为 0；带 pattern 时乘以 f(θ,φ)。
        """
        dirs = np.asarray(dirs, dtype=float)
        cos_t = np.clip(dirs[..., 2], -1.0, 1.0)
        f = np.ones(np.broadcast_shapes(cos_t.shape, ()), dtype=float)
        if self.emission_na is not None:
            f = f * (cos_t >= np.cos(self.emission_half_angle))
        fn = self._pattern_fn()
        if fn is not None:
            theta = np.arccos(cos_t)
            phi = np.arctan2(dirs[..., 1], dirs[..., 0])
            f = f * fn(theta, phi)
        return f

    def pattern_mean_cos(self) -> float:
        """⟨f·cosθ⟩ 对半球积分 / π：用来算总功率与"等效朗伯因子"（数值积分）。"""
        if not self.has_pattern:
            return 1.0
        mu = np.linspace(1e-4, 1.0, 400)          # cosθ
        phi = np.linspace(0.0, 2.0 * np.pi, 361)
        MU, PHI = np.meshgrid(mu, phi, indexing="ij")
        th = np.arccos(MU)
        dirs = np.stack([np.sin(th) * np.cos(PHI), np.sin(th) * np.sin(PHI), MU], axis=-1)
        f = self.angular_factor(dirs)
        # ∫ f cosθ dΩ = ∫∫ f cosθ sinθ dθ dφ = ∫∫ f μ dμ dφ
        integ = np.trapezoid(np.trapezoid(f * MU, PHI, axis=1), mu)
        return float(integ / np.pi)

    # ------------------------------------------------------------------ 抽样
    @property
    def emission_half_angle(self) -> float:
        """发光锥半角（rad）。无限制时返回 pi/2。"""
        if self.emission_na is None:
            return np.pi / 2.0
        return float(np.arcsin(np.clip(self.emission_na, 1e-6, 1.0)))

    @property
    def domain_area_mm2(self) -> float:
        """抽样域面积（mm^2）：限定了 domain_radius 时是中央圆盘，否则等于源面积。"""
        if self.domain_radius is not None:
            return float(np.pi * self.domain_radius ** 2)
        return self.area_mm2

    def sample(self, n: int, z_ep: float, r_ep: float, rng: np.random.Generator,
               inflate: float = 1.03, n_total: int | None = None):
        if self.emission_na is not None:
            return self._sample_cone(n, rng, n_total)
        origin = self._sample_points(n, rng)
        aim, d_area = _pupil_disc(rng, n, z_ep, r_ep, inflate, n_total)
        vec = aim - origin
        dist = np.linalg.norm(vec, axis=1)
        dirs = vec / dist[:, None]
        cos_p = np.abs(dirs[:, 2])
        d_omega = cos_p * d_area / dist ** 2
        cos_s = np.clip(dirs[:, 2], 0.0, None)  # 朗伯余弦（源面法线为 +z）
        # 面积元按"抽样域"计：限定了 domain_radius 时每条光线代表域内的 A/N
        weights = self.radiance * self.domain_area_mm2 * 1.0e-6 * cos_s * d_omega
        if self.has_pattern:
            # 角向分布只是把每条光线的辐亮度按 f(θ,φ) 调制，几何权重不变
            weights = weights * self.angular_factor(dirs)
        return origin, dirs, weights

    def _sample_cone(self, n: int, rng: np.random.Generator, n_total: int | None = None):
        """窄发散角：源面上均匀取点 + 发光锥内均匀立体角取方向。

        抽样空间是 (面积 × 立体角)，共 N 个样本，每个样本代表 A*Omega/N，
        所以单条光线功率 = L * cos(theta_s) * A * Omega / N（注意只除一次 N）。
        """
        n_total = int(n_total or n)
        origin = self._sample_points(n, rng)
        u = self.emission_half_angle
        cos_u = np.cos(u)
        cos_t = cos_u + (1.0 - cos_u) * rng.random(n)      # 立体角均匀
        sin_t = np.sqrt(np.clip(1.0 - cos_t ** 2, 0.0, None))
        phi = 2.0 * np.pi * rng.random(n)
        dirs = np.stack([sin_t * np.cos(phi), sin_t * np.sin(phi), cos_t], axis=1)
        omega = 2.0 * np.pi * (1.0 - cos_u)                 # 发光锥立体角 (sr)
        area_m2 = self.domain_area_mm2 * 1.0e-6
        weights = self.radiance * cos_t * area_m2 * omega / n_total
        return origin, dirs, weights

    def emitted_power(self) -> float:
        """发光总功率。

        朗伯：L*A*pi；窄锥：L*A*2*pi*(1-cos u)；带角向分布：L*A*pi*⟨f·cosθ⟩。
        """
        if self.has_pattern:
            return float(self.radiance * self.area * np.pi * self.pattern_mean_cos())
        if self.emission_na is None:
            return float(self.radiance * self.area * np.pi)
        omega = 2.0 * np.pi * (1.0 - np.cos(self.emission_half_angle))
        return float(self.radiance * self.domain_area_mm2 * 1.0e-6 * omega)