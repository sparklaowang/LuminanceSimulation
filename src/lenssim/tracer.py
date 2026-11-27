"""自研的顺序光线追迹内核（numpy 向量化，按块处理以控制内存）。

物理假设：
  * 旋转对称的理想球面/平面，几何光学（标量、无偏振）；
  * 逐条光线携带波长，因此色散天然支持；
  * 光线与各面有效半口径比较，超出口径即判为遮挡（渐晕），并记录遮挡面；
  * 全反射按"打断"处理并计数（本系统内不应出现）。
"""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np

from .system import LensSystem

_TINY = 1e-12


@dataclass
class TraceResult:
    """追迹结果（只对最后一面的像面求交）。"""

    hit: np.ndarray            # (N, 3) 与像面的交点；未到达者为最后一次有效值
    directions: np.ndarray     # (N, 3) 到达像面时的单位方向
    opl: np.ndarray            # (N,) 物面到像面的光程（mm）
    alive: np.ndarray          # (N,) 是否顺利到达像面
    blocked_at: np.ndarray     # (N,) 被面口径遮挡的面序号，-1 表示未
    n_rays: int
    records: dict[int, tuple[np.ndarray, np.ndarray]] = field(default_factory=dict)
    baffle_blocked: np.ndarray | None = None  # (N,) 被第几个挡板挡住，-1 表示未

    @property
    def throughput(self) -> float:
        return float(np.mean(self.alive)) if self.n_rays else 0.0

    def blocked_summary(self) -> dict[int, int]:
        vals, cnts = np.unique(self.blocked_at[self.blocked_at >= 0], return_counts=True)
        return {int(v): int(c) for v, c in zip(vals, cnts)}

    def baffle_summary(self) -> dict[int, int]:
        if self.baffle_blocked is None:
            return {}
        arr = self.baffle_blocked
        vals, cnts = np.unique(arr[arr >= 0], return_counts=True)
        return {int(v): int(c) for v, c in zip(vals, cnts)}


def _normalize(v: np.ndarray) -> np.ndarray:
    norm = np.linalg.norm(v, axis=-1, keepdims=True)
    norm[norm < _TINY] = 1.0
    return v / norm


def _baffles_per_surface(baffles: list, zs: np.ndarray) -> list[list]:
    """把挡板分配到"可能与之相交"的追迹段上，避免每段都算一遍。

    第 i 段是从 z_{i-1} 到 z_i（第 0 段的起点是源面，用 -inf 处理）。
    """
    out: list[list] = [[] for _ in zs]
    if not baffles:
        return out
    z_prev = [-np.inf] + [float(z) for z in zs[:-1]]
    for j, b in enumerate(baffles):
        if b.kind == "tube":
            lo, hi = float(b.z_start), float(b.z_end)
        else:
            lo = hi = float(b.z)
        for i in range(len(zs)):
            a, c = z_prev[i], float(zs[i])
            if hi >= a - 1e-9 and lo <= c + 1e-9:
                out[i].append((j, b))
    return out


def _trace_chunk(
    system: LensSystem,
    origins: np.ndarray,
    directions: np.ndarray,
    wl_nm: np.ndarray,
    record_indices: tuple[int, ...] = (),
    baffles: list | None = None,
) -> TraceResult:
    n = origins.shape[0]
    pos = origins.astype(float, copy=True)
    dirs = _normalize(directions.astype(float, copy=True))
    alive = np.ones(n, dtype=bool)
    blocked = np.full(n, -1, dtype=int)
    baf_idx = np.full(n, -1, dtype=int)
    opl = np.zeros(n, dtype=float)
    n_cur = np.ones(n, dtype=float)  # 物方为空气
    records: dict[int, tuple[np.ndarray, np.ndarray]] = {}
    baffles = list(baffles or [])
    seg_baffles = _baffles_per_surface(baffles, system.z) if baffles else None
    # 折射率按玻璃名缓存：一块玻璃只算一次色散，而不是每个面每批都算
    n_cache: dict[str, np.ndarray] = {}

    for i, surf in enumerate(system.surfaces):
        z_i = system.z[i]

        if surf.is_plane:
            dz = dirs[:, 2]
            with np.errstate(divide="ignore", invalid="ignore"):
                t = (z_i - pos[:, 2]) / dz
            t = np.where(np.abs(dz) > _TINY, t, np.inf)
            center = None
        else:
            radius = float(surf.radius)
            center = np.array([0.0, 0.0, z_i + radius])
            o = pos - center
            b = 2.0 * np.einsum("ij,ij->i", o, dirs)
            c = np.einsum("ij,ij->i", o, o) - radius * radius
            disc = b * b - 4.0 * c
            sq = np.sqrt(np.maximum(disc, 0.0))
            t2 = (-b - sq) / 2.0
            t1 = (-b + sq) / 2.0
            t = np.where(t2 > _TINY, t2, t1)
            t = np.where((disc >= 0.0) & np.isfinite(t) & (t > _TINY), t, np.inf)

        ok = alive & np.isfinite(t)
        alive &= ok
        t = np.where(alive, t, 0.0)

        # 这一段（上一位置 -> 本面）之间如果有挡板，先做拦光
        if seg_baffles:
            for j, baf in seg_baffles[i]:
                if not np.any(alive):
                    break
                hit_b = baf.blocks_segment(pos, dirs, t)
                kill = alive & hit_b
                if np.any(kill):
                    baf_idx[kill] = j
                    alive &= ~kill

        hit = pos + t[:, None] * dirs
        opl = opl + n_cur * t

        # 有效口径（渐晕）检查
        r_hit = np.hypot(hit[:, 0], hit[:, 1])
        clipped = alive & (r_hit > surf.semi_aperture)
        blocked[clipped] = i
        alive &= ~clipped

        if i in record_indices:
            records[i] = (hit.copy(), opl.copy())

        if surf.is_image:
            pos = hit
            continue

        # 法线（统一指向入射侧）
        if center is None:
            normal = np.zeros_like(dirs)
            normal[:, 2] = -1.0
        else:
            normal = _normalize(hit - center)
        flip = np.einsum("ij,ij->i", dirs, normal) > 0.0
        normal[flip] *= -1.0

        n1 = n_cur
        gl = surf.glass
        n2 = n_cache.get(gl)
        if n2 is None:
            n2 = np.broadcast_to(system.index_after(i, wl_nm), (n,)).astype(float)
            n_cache[gl] = n2
        cos_i = -np.einsum("ij,ij->i", dirs, normal)
        cos_i = np.clip(cos_i, 0.0, 1.0)
        mu = n1 / n2
        sin2_t = mu * mu * (1.0 - cos_i * cos_i)
        tir = sin2_t > 1.0
        if np.any(tir & alive):
            blocked[tir & alive] = i
            alive &= ~tir
        cos_t = np.sqrt(np.maximum(1.0 - sin2_t, 0.0))
        new_dir = mu[:, None] * dirs + (mu * cos_i - cos_t)[:, None] * normal
        dirs = np.where(alive[:, None], _normalize(new_dir), dirs)
        n_cur = np.where(alive, n2, n_cur)
        pos = hit

    return TraceResult(
        hit=pos,
        directions=dirs,
        opl=opl,
        alive=alive,
        blocked_at=blocked,
        n_rays=n,
        records=records,
        baffle_blocked=baf_idx,
    )


def trace(
    system: LensSystem,
    origins: np.ndarray,
    directions: np.ndarray,
    wl_nm,
    chunk: int = 2_000_000,
    record_indices: tuple[int, ...] = (),
    baffles: list | None = None,
) -> TraceResult:
    """顺序追迹一批光线（可跨块），返回合并后的结果。"""
    origins = np.atleast_2d(np.asarray(origins, dtype=float))
    directions = np.asarray(directions, dtype=float)
    if directions.ndim == 1:
        directions = np.broadcast_to(directions, origins.shape).copy()
    n = origins.shape[0]

    wl_full = np.broadcast_to(np.asarray(wl_nm, dtype=float), (n,))

    hits, dirs_out, opls, alives, blockeds, baf_killed = [], [], [], [], [], []
    records: dict[int, list] = {i: [] for i in record_indices}
    for start in range(0, n, chunk):
        stop = min(start + chunk, n)
        res = _trace_chunk(
            system,
            origins[start:stop],
            directions[start:stop],
            wl_full[start:stop],
            record_indices,
            baffles,
        )
        hits.append(res.hit)
        dirs_out.append(res.directions)
        opls.append(res.opl)
        alives.append(res.alive)
        blockeds.append(res.blocked_at)
        baf_killed.append(res.baffle_blocked)
        for i in record_indices:
            records[i].append(res.records[i])

    merged = TraceResult(
        hit=np.concatenate(hits, axis=0),
        directions=np.concatenate(dirs_out, axis=0),
        opl=np.concatenate(opls, axis=0),
        alive=np.concatenate(alives, axis=0),
        blocked_at=np.concatenate(blockeds, axis=0),
        n_rays=n,
        baffle_blocked=np.concatenate(baf_killed, axis=0),
    )
    for i in record_indices:
        h = np.concatenate([r[0] for r in records[i]], axis=0)
        o = np.concatenate([r[1] for r in records[i]], axis=0)
        merged.records[i] = (h, o)
    return merged


class TraceSystem:
    """在 LensSystem 之上的一层便捷封装（NA、光斑、光扇等）。"""

    def __init__(self, system: LensSystem, baffles: list | None = None):
        self.system = system
        self.baffles = list(baffles or [])

    # ------------------------------------------------------------------ 工具
    def image_space_na(self, wl_nm: float, object_distance: float, r_aim: float | None = None) -> float:
        """真实边缘光线在像方的 sin(u')。"""
        z_ep, r_ep = self.system.entrance_pupil(wl_nm, object_distance)
        if r_aim is None:
            r_aim = 0.95 * r_ep  # 留余量，避开光阑边缘被切（真实光线的光瞳偏差会让边缘略大）
        origin = np.array([[0.0, 0.0, -float(object_distance)]])
        aim = np.array([[r_aim, 0.0, z_ep]])
        res = trace(self.system, origin, aim - origin, wl_nm, baffles=self.baffles)
        if not res.alive[0]:
            return float("nan")
        d = res.directions[0]
        return float(np.hypot(d[0], d[1]))

    def spot(
        self,
        wl_nm: float,
        object_distance: float,
        field_height: float = 0.0,
        n_pupil: int = 64,
        ring: bool = False,
        seed: int = 0,
    ) -> TraceResult:
        """某一物高点的点列图（在入瞳内均匀取样）。"""
        rng = np.random.default_rng(seed)
        z_ep, r_ep = self.system.entrance_pupil(wl_nm, object_distance)
        if ring:
            r = np.full(n_pupil, r_ep)
            a = 2.0 * np.pi * np.arange(n_pupil) / n_pupil
        else:
            r = r_ep * np.sqrt(rng.random(n_pupil))
            a = 2.0 * np.pi * rng.random(n_pupil)
        aim = np.stack([r * np.cos(a), r * np.sin(a), np.full(n_pupil, z_ep)], axis=1)
        origin = np.tile([0.0, field_height, -float(object_distance)], (n_pupil, 1))
        return trace(self.system, origin, aim - origin, wl_nm, baffles=self.baffles)

    def fan(
        self,
        wl_nm: float,
        object_distance: float,
        field_height: float = 0.0,
        n_rays: int = 33,
        tangential: bool = True,
    ) -> TraceResult:
        """子午（tangential，在 y-z 平面内）/ 弧矢（sagittal，在 x-z 平面内）光扇。"""
        z_ep, r_ep = self.system.entrance_pupil(wl_nm, object_distance)
        s = np.linspace(-1.0, 1.0, n_rays) * r_ep * 0.999
        if tangential:
            aim = np.stack([np.zeros_like(s), s, np.full(n_rays, z_ep)], axis=1)
            origin = np.tile([0.0, field_height, -float(object_distance)], (n_rays, 1))
        else:
            aim = np.stack([s, np.zeros_like(s), np.full(n_rays, z_ep)], axis=1)
            origin = np.tile([field_height, 0.0, -float(object_distance)], (n_rays, 1))
        return trace(self.system, origin, aim - origin, wl_nm, baffles=self.baffles)