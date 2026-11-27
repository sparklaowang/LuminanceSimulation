"""脚本公用工具：路径、参数、绘图风格、光路绘制、结果汇总。"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
RESULTS = ROOT / "results"
RESULTS.mkdir(parents=True, exist_ok=True)

import matplotlib  # noqa: E402

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

plt.rcParams["font.sans-serif"] = ["Microsoft YaHei", "SimHei", "DejaVu Sans"]
plt.rcParams["axes.unicode_minus"] = False
plt.rcParams["figure.dpi"] = 110
plt.rcParams["savefig.dpi"] = 160
plt.rcParams["savefig.bbox"] = "tight"

from lenssim.system import LensSystem  # noqa: E402

DATA = ROOT / "data" / "cooke_triplet_f50.json"


def load_system(path: Path | str | None = None, **kwargs) -> LensSystem:
    """读入镜头：.json（本仓库）/ .zmx（Zemax）/ .seq、.len（CODE V）。"""
    return LensSystem.from_file(path or DATA, **kwargs)


def base_parser(desc: str) -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description=desc)
    p.add_argument("--rays", type=float, default=4.0e6, help="蒙特卡洛光线数")
    p.add_argument("--spectrum", default="mono:550", help="mono:550 / fdc / planck:2856 / file:xxx.csv")
    p.add_argument("--seed", type=int, default=2024)
    p.add_argument("--object-distance", type=float, default=300.0)
    p.add_argument("--wavelength-nm", type=float, default=550.0, help="近轴/对焦/衍射使用的参考波长")
    return p


def out_path(name: str) -> Path:
    """results/ 下的输出路径；name 可带子目录（如 'point_source/xxx.png'），自动建目录。"""
    out = RESULTS / name
    out.parent.mkdir(parents=True, exist_ok=True)
    return out


def savefig(fig, name: str) -> Path:
    out = out_path(name)
    fig.savefig(out)
    plt.close(fig)
    print(f"  图已保存: {out.relative_to(RESULTS)}")
    return out


def save_json(name: str, payload: dict) -> Path:
    out = out_path(name)
    with open(out, "w", encoding="utf-8") as fh:
        json.dump(payload, fh, ensure_ascii=False, indent=2, default=float)
    print(f"  数据已保存: {out.relative_to(RESULTS)}")
    return out


# ---------------------------------------------------------------------- 光路绘制
def surface_curve(surf, z: float, n: int = 241):
    h = float(surf.semi_aperture)
    y = np.linspace(-h, h, n)
    if surf.is_plane:
        x = np.full_like(y, z)
    else:
        r = float(surf.radius)
        sag = r - np.sign(r) * np.sqrt(np.maximum(r * r - y * y, 1e-12))
        x = z + sag
    return x, y


def draw_system(ax, system: LensSystem, color_lens="#8fb8de", color_stop="k", alpha=0.55):
    """画镜片截面（按相邻两面成对填充）与光阑。"""
    curves = [surface_curve(s, system.z[i]) for i, s in enumerate(system.surfaces)]
    i = 0
    while i < system.n_surfaces - 2:
        # 一个面之后是玻璃 => 该面与下一面属于同一片玻璃
        if system.surfaces[i].glass.lower() != "air":
            x1, y1 = curves[i]
            x2, y2 = curves[i + 1]
            ax.fill(
                np.concatenate([x1, x2[::-1]]),
                np.concatenate([y1, y2[::-1]]),
                facecolor=color_lens,
                edgecolor="#3a6a9a",
                alpha=alpha,
                lw=0.8,
                zorder=2,
            )
            i += 2
        else:
            i += 1
    # 光阑
    si = system.stop_index
    z_stop = system.z[si]
    h = system.surfaces[si].semi_aperture
    ax.plot([z_stop, z_stop], [-h, h], color=color_stop, lw=2.0, zorder=3)
    ax.annotate("STOP", (z_stop, h), textcoords="offset points", xytext=(0, 4), ha="center", fontsize=7)
    # 像面
    ax.plot([system.z[-1], system.z[-1]], [-12.0, 12.0], color="#c0392b", lw=2.0, zorder=3)
    ax.annotate("像面 (36×24)", (system.z[-1], 12.0), textcoords="offset points", xytext=(-2, 4),
                ha="right", fontsize=7)


def draw_ray_path(ax, system: LensSystem, origin, hit_points, color="C0", alpha=0.6, lw=0.6):
    """hit_points: (n_surfaces, 3) 各面交点。"""
    z = np.concatenate([[origin[2]], hit_points[:, 2]])
    y = np.concatenate([[origin[1]], hit_points[:, 1]])
    ax.plot(z, y, color=color, alpha=alpha, lw=lw, zorder=4)  


def draw_fan(ax, system: LensSystem, object_distance: float, field_height: float, wl_nm: float,
             n_rays: int = 15, color="C0", tangential: bool = True):
    """画一束子午/弧矢光扇（从物点穿过入瞳到像面）。"""
    from lenssim.tracer import trace

    z_ep, r_ep = system.entrance_pupil(wl_nm, object_distance)
    s = np.linspace(-1.0, 1.0, n_rays) * r_ep * 0.98
    if not tangential:
        # 弧矢光扇在 y-z 投影里会缩成一条线，这里只画子午光扇
        tangential = True
    aim = np.stack([np.zeros_like(s), s, np.full(n_rays, z_ep)], axis=1)
    origin = np.tile([0.0, field_height, -object_distance], (n_rays, 1))
    idx = tuple(range(system.n_surfaces))
    res = trace(system, origin, aim - origin, wl_nm, record_indices=idx)
    for k in range(n_rays):
        if not res.alive[k]:
            continue
        pts = np.array([res.records[i][0][k] for i in idx])
        draw_ray_path(ax, system, origin[k], pts, color=color, alpha=0.55, lw=0.5)