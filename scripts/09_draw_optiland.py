"""用 optiland 画光路（可复用于任意场景配置）：镜头/光线/口径由 optiland 画，我们只叠加非序列元素。

用法：
    python scripts/09_draw_optiland.py --config configs/scene_defocus.yaml
    python scripts/09_draw_optiland.py --config configs/scene_near_field.yaml --num-rays 7

为什么这样分工：optiland 的 `Optic.draw()` 对"序列镜头 + 光瞳光线 + 机械口径"是最好用的，
但它的序列模型表达不了"大面光源 / 环形挡板 / 把探测器放在合焦面之外"，所以：
  * 镜头与光线  -> optiland.draw()
  * 光源盘、挡板、接收面、虚焦标注 -> matplotlib 叠加
产物： results/layout/draw_<场景名>.png
"""

from __future__ import annotations

import argparse
import sys
import warnings
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "scripts"))
warnings.filterwarnings("ignore")

from _common import plt, savefig  # noqa: E402

import optiland.rays as OR  # noqa: E402
from optiland.optic import Optic  # noqa: E402
from optiland.physical_apertures import RadialAperture  # noqa: E402

from lenssim.scene import load_scene  # noqa: E402
from lenssim.tracer import trace  # noqa: E402

WL = 550.0


def build_optic(sysm, object_distance: float, image_distance: float, epd: float = 10.0,
                fields: tuple[float, ...] = (0.0,)) -> Optic:
    """把自研处方搬进 optiland：物面距离、各面半径/厚度/材料/半口径、像面位置。"""
    o = Optic()
    o.surfaces.add(index=0, thickness=float(object_distance))
    for i, s in enumerate(sysm.surfaces[:-1]):
        o.surfaces.add(index=i + 1,
                       radius=(float("inf") if s.is_plane else float(s.radius)),
                       thickness=float(s.thickness),
                       material=(s.glass or "air"),
                       is_stop=bool(s.is_stop))
        # 注意两个坑：
        #  1) `add(..., semi_aperture=...)` 会被 optiland **静默忽略**；
        #  2) 光设 `semi_aperture` 属性也没用——画图与信息面板读的是 `surface.aperture`
        #     这个物理口径对象（`RadialAperture.r_max`）。两处都设，才能画出正确镜片。
        o.surfaces[i + 1].semi_aperture = float(s.semi_aperture)
        o.surfaces[i + 1].aperture = RadialAperture(r_max=float(s.semi_aperture))
    # 像面：把末面厚度改成想要的像距
    o.surfaces[-1].thickness = float(image_distance)
    o.surfaces.add(index=len(sysm.surfaces))
    o.wavelengths.add(WL / 1000.0, is_primary=True)
    o.set_aperture(aperture_type="EPD", value=float(epd))
    o.fields.set_type("object_height")
    for y in fields:
        o.fields.add(y=float(y))
    return o


def slice_magnification(sysm, od: float, z_recv: float, h: float = 1.0) -> float:
    """接收面切片处的等效放大率：由物方 h 处的主光线（瞄准入瞳中心）落点求得。"""
    z_ep, _ = sysm.entrance_pupil(WL, od)
    org = np.array([[0.0, -h, -od], [0.0, h, -od]])
    aim = np.array([[0.0, 0.0, z_ep], [0.0, 0.0, z_ep]])
    d = aim - org
    d /= np.linalg.norm(d, axis=1, keepdims=True)
    s2 = sysm.copy()
    s2.image_distance = float(z_recv) - float(s2.z[-2])
    r = trace(s2, org, d, WL)
    return float((r.hit[1, 1] - r.hit[0, 1]) / (2.0 * h))


def main() -> int:
    ap = argparse.ArgumentParser(description="用 optiland 画光路并叠加非序列元素")
    ap.add_argument("--config", required=True)
    ap.add_argument("--receiver", default=None, help="用哪个接收体（缺省取第一个）")
    ap.add_argument("--num-rays", type=int, default=5)
    ap.add_argument("--zoom", default=None,
                    help="只看某个 z 区间放大检查镜片画法，如 --zoom 0,22（同时把纵轴收到 ±11）")
    ap.add_argument("--out", default=None)
    args = ap.parse_args()

    scene = load_scene(ROOT / args.config)
    rec_name = args.receiver or list(scene.receivers)[0]
    rec = scene.receivers[rec_name]
    sysm = scene.system_at_receiver(rec_name)
    od = float(scene._object_distance())
    z_recv = float(sysm.z[-1])
    img_dist = float(sysm.image_distance)

    size = rec.get("size") or [2 * float(rec.get("half_width", 9)), 2 * float(rec.get("half_width", 9))]
    half_w = float(size[0]) / 2
    m_slice = slice_magnification(sysm, od, z_recv)
    h_field = half_w / max(abs(m_slice), 1e-6)

    print(f"场景 {scene.name}: od={od:.2f} mm, 接收面 z={z_recv:.3f} mm, "
          f"等效像距 {img_dist:.4f} mm, 切片放大率 {m_slice:+.4f}, 视场 ±{h_field:.2f} mm")

    # optiland 的像面就是我们的接收面：末面厚度 = 等效像距
    fields = (0.0, round(h_field * 0.5, 3), round(h_field, 3), -round(h_field, 3))
    opt = build_optic(sysm, od, img_dist, fields=fields)
    try:  # 打印一下 optiland 认定的像面位置，便于核对
        pos = np.asarray(opt.surfaces.positions, float).ravel()
        print("  optiland 面 z:", np.round(pos[1:], 4), "（像面应等于", round(z_recv, 4), "）")
    except Exception:  # noqa: BLE001
        pass

    zoom = None
    if args.zoom:
        z0, z1 = (float(v) for v in str(args.zoom).split(","))
        zoom = (z0, z1)
    ret = opt.draw(fields="all", wavelengths="primary", num_rays=args.num_rays,
                   projection="YZ", show_apertures=True, hide_vignetted=False,
                   xlim=zoom,
                   ylim=(-11.0, 11.0) if zoom else None,
                   figsize=(11, 4.2) if not zoom else (9, 4.2), show=False)
    fig = ret[0] if isinstance(ret, tuple) else plt.gcf()
    ax = fig.axes[0]

    # ---- 叠加：光源盘、挡板、接收面标注 ----
    src = scene.sources[list(scene.sources)[0]]
    r_src = float(src.get("diameter", 60)) / 2 if "diameter" in src else \
        float(src.get("size", [60, 60])[0]) / 2
    z_src = -od
    ax.add_patch(plt.Rectangle((z_src, -r_src), 1.2, 2 * r_src, color="C1", alpha=0.85, zorder=6))
    ax.annotate(f"Ø{2 * r_src:.0f} 光源盘", xy=(z_src + 1.2, r_src * 0.7),
                xytext=(6, 0), textcoords="offset points", fontsize=8, color="C1",
                va="center", zorder=7)
    for b in scene.baffles:
        if b.kind == "tube":
            continue
        ax.plot([b.z, b.z], [b.r_inner, min(b.r_outer, r_src * 2)], color="k", lw=7,
                solid_capstyle="butt", zorder=6)
        ax.plot([b.z, b.z], [-b.r_inner, -min(b.r_outer, r_src * 2)], color="k", lw=7,
                solid_capstyle="butt", zorder=6)
        ax.annotate(f"挡板 r<{b.r_inner:.2f} 通光", xy=(b.z, min(b.r_outer, r_src * 2) + 2),
                    fontsize=7, color="k", ha="center", zorder=7)
    ax.axvline(z_recv, color="C3", lw=3, zorder=5)
    z_focus = float(sysm.z[-2]) + float(sysm.paraxial_image_distance(WL, od))
    note = (f"接收面 z={z_recv:.2f}"
            + (f"\nod={od:.0f} mm 的共轭像面在 z={z_focus:.2f}（差 {z_focus - z_recv:.1f} mm 未合焦）"
               if abs(z_focus - z_recv) > 0.5 else "\n（正好在共轭像面上）"))
    ax.annotate(note, xy=(z_recv, -half_w), xytext=(-10, -34), textcoords="offset points",
                fontsize=7.5, color="C3", ha="right", zorder=7)

    # ---- 在接收面上标出每个视场的光束弥散（虚焦看得见）----
    z_ep, r_ep = sysm.entrance_pupil(WL, od)
    spread_max = 0.0
    fracs = (0.0, 0.6, -0.6, 0.9, -0.9)      # 子午方向取几条代表光线（含 90% 口径）
    for fy in fields:
        if abs(fy) < 1e-9:
            continue
        org = np.array([[0.0, fy, -od]] * len(fracs))
        aim = np.array([[0.0, f * r_ep, z_ep] for f in fracs])
        v = aim - org
        v /= np.linalg.norm(v, axis=1, keepdims=True)
        r3 = trace(sysm, org, v, WL)
        yy = r3.hit[r3.alive, 1]
        if yy.size < 3:
            continue
        y_lo, y_hi = float(yy.min()), float(yy.max())
        # 在接收面左侧画一个"⊏"括号标出该视场的光束弥散宽度
        span = 2.0
        ax.plot([z_recv - span, z_recv], [y_lo, y_lo], color="C3", lw=1.2, zorder=8)
        ax.plot([z_recv - span, z_recv], [y_hi, y_hi], color="C3", lw=1.2, zorder=8)
        ax.plot([z_recv - span] * 2, [y_lo, y_hi], color="C3", lw=1.2, zorder=8)
        tube = y_hi - y_lo
        spread_max = max(spread_max, tube)
        ax.annotate(f"弥散≈{tube:.1f} mm\n(y′={0.5*(y_lo+y_hi):+.1f})",
                    xy=(z_recv - span, 0.5 * (y_lo + y_hi)), xytext=(-6, 0),
                    textcoords="offset points", ha="right", va="center",
                    fontsize=7, color="C3", zorder=8)
    ax.set_title(f"{scene.name}：光路图（optiland draw）+ 非序列元素叠加；od={od:.0f} mm，"
                 f"接收面 z={z_recv:.2f} mm，m_slice={m_slice:+.3f}"
                 + (f"，最大弥散 {spread_max:.2f} mm" if spread_max > 0 else ""), fontsize=9.5)
    ax.grid(alpha=0.2)
    if not zoom:      # 大弥散时把纵轴放宽一点，别把光线裁在画外（放大模式保持不动）
        y_lo_lim, y_hi_lim = ax.get_ylim()
        ax.set_ylim(min(y_lo_lim, -max(half_w * 1.25, 20.0)),
                    max(y_hi_lim, max(half_w * 1.25, 20.0)))
    out = args.out or f"layout/draw_{scene.name}"
    savefig(fig, f"{out}.png")
    print(f"→ results/{out}.png")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())