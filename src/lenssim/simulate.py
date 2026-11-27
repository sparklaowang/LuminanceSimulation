"""蒙特卡洛照度仿真流程：光源抽样 -> 顺序追迹 -> 探测器分箱 -> 能量核算。"""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np

from .detector import Detector
from .spectrum import Spectrum
from .system import LensSystem
from .tracer import trace


@dataclass
class MCResult:
    n_rays: int
    power_sampled: float          # 光源按抽样权重给出的总功率
    power_detector: float         # 落在探测器范围内的功率
    n_alive: int
    blocked: dict[int, int] = field(default_factory=dict)
    per_wl_power: dict[float, float] = field(default_factory=dict)
    throughput: float = 0.0
    baffle_blocked: dict[int, int] = field(default_factory=dict)
    engine: str = "numpy"


def run_monte_carlo(
    system: LensSystem,
    source,
    spectrum: Spectrum,
    detector: Detector,
    n_rays: int,
    rng: np.random.Generator,
    object_distance: float,
    wl_ref: float = 550.0,
    chunk: int = 1_000_000,
    inflate: float = 1.03,
    baffles: list | None = None,
    n_total: int | None = None,
    engine: str = "auto",
) -> MCResult:
    """分块抽样 + 追迹 + 分箱。返回能量统计，图/表由调用方生成。

    n_total: 本次调用代表的"总光线数"（多进程时传全体总数，保证各进程权重相加 = 1）。
    engine : 'auto' | 'numba' | 'numpy'。auto = 有 numba 就用编译内核（约 5x 快）。
    """
    z_ep, r_ep = system.entrance_pupil(wl_ref, object_distance)
    n_total = int(n_total or n_rays)

    compiled = None
    eng = str(engine).lower()
    if eng in ("auto", "numba"):
        try:
            from .tracer_numba import NumbaTracer, available as _nb_ok

            if _nb_ok():
                compiled = NumbaTracer(system, baffles)
                eng = "numba"
        except Exception:  # noqa: BLE001
            compiled = None
    if compiled is None:
        eng = "numpy"
    power_sampled = 0.0
    power_det = 0.0
    n_alive = 0
    blocked: dict[int, int] = {}
    baffle_blocked: dict[int, int] = {}
    per_wl: dict[float, float] = {}

    x0, x1 = detector.x_limits
    y0, y1 = detector.y_limits
    done = 0
    while done < n_rays:
        nc = int(min(chunk, n_rays - done))
        origin, dirs, w = source.sample(nc, z_ep, r_ep, rng, inflate=inflate, n_total=n_total)
        wl = spectrum.sample(nc, rng)
        if compiled is not None:
            res = compiled.trace(origin, dirs, wl, chunk=chunk)
        else:
            res = trace(system, origin, dirs, wl, chunk=chunk, baffles=baffles)

        alive = res.alive
        n_alive += int(alive.sum())
        power_sampled += float(w.sum())
        for k, v in res.blocked_summary().items():
            blocked[k] = blocked.get(k, 0) + v
        for k, v in res.baffle_summary().items():
            baffle_blocked[k] = baffle_blocked.get(k, 0) + v

        hit = res.hit[alive]
        wa = w[alive]
        in_range = (hit[:, 0] >= x0) & (hit[:, 0] < x1) & (hit[:, 1] >= y0) & (hit[:, 1] < y1)
        wl_alive = wl[alive][in_range]
        detector.accumulate(hit[in_range, 0], hit[in_range, 1], wa[in_range], wl_nm=wl_alive)
        power_det += float(wa[in_range].sum())

        if spectrum.wls_nm.size > 1:
            wla = wl[alive][in_range]
            wla_w = wa[in_range]
            for lam in np.unique(wla):
                per_wl[float(lam)] = per_wl.get(float(lam), 0.0) + float(wla_w[wla == lam].sum())

        done += nc

    return MCResult(
        n_rays=int(n_rays),
        power_sampled=power_sampled,
        power_detector=power_det,
        n_alive=n_alive,
        blocked=blocked,
        per_wl_power=per_wl,
        throughput=float(n_alive / n_rays) if n_rays else 0.0,
        baffle_blocked=baffle_blocked,
        engine=eng,
    )