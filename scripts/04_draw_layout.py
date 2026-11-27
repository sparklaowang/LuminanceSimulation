"""画光路图：全视场光扇 + 镜头局部放大 + 入瞳/光阑/像面标注。

运行：conda run -n lenssim python scripts/04_draw_layout.py
"""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))

from _common import draw_fan, draw_system, load_system, plt, savefig  # noqa: E402

WL, OD = 550.0, 300.0


def main() -> int:
    system = load_system()
    focus = system.solve_image_distance(WL, OD)
    pd = system.paraxial_data(WL, OD)
    z_ep, r_ep = system.entrance_pupil(WL, OD)

    fig, axes = plt.subplots(2, 1, figsize=(12.5, 8.5), gridspec_kw={"height_ratios": [1.0, 1.6]})

    # ---------------- 全视场（含物面）
    ax = axes[0]
    draw_system(ax, system)
    for fld, c in ((0.0, "C0"), (14.0, "C2"), (20.0, "C3")):
        h = OD * np.tan(np.deg2rad(fld))
        draw_fan(ax, system, OD, h, WL, n_rays=11, color=c)
    ax.set_xlim(-OD * 1.02, system.z[-1] + 6)
    ax.set_ylim(-135, 135)
    ax.set_xlabel("z (mm)")
    ax.set_ylabel("y (mm)")
    ax.set_title(
        f"Cooke 三片式 50 mm F/5（SK16/F2/SK16）对 300 mm 物距成像："
        f"m = {pd['magnification']:.3f}，像距 {system.image_distance:.2f} mm",
        fontsize=10,
    )
    ax.grid(alpha=0.25)
    ax.annotate("物面", (-OD, 0), textcoords="offset points", xytext=(0, -14), ha="center", fontsize=8)

    # ---------------- 镜头局部放大
    ax = axes[1]
    draw_system(ax, system)
    for fld, c in ((0.0, "C0"), (14.0, "C2"), (20.0, "C3")):
        h = OD * np.tan(np.deg2rad(fld))
        draw_fan(ax, system, OD, h, WL, n_rays=15, color=c)
    ax.set_xlim(-3.0, system.z[-1] + 3.0)
    ax.set_ylim(-9.5, 9.5)
    ax.set_xlabel("z (mm)")
    ax.set_ylabel("y (mm)")
    ax.set_title("镜头局部：0° / 14° / 20° 视场子午光扇（每束 15 条光线，全孔径）", fontsize=10)
    ax.grid(alpha=0.25)

    # 标注入瞳
    ax.annotate(
        f"入瞳 z={z_ep:.2f} mm, r={r_ep:.2f} mm",
        xy=(z_ep, r_ep),
        xytext=(-60, 30),
        textcoords="offset points",
        fontsize=7,
        arrowprops=dict(arrowstyle="->", lw=0.7),
    )
    ax.annotate(
        f"设计像距(∞) {system.surfaces[-2].thickness - focus['focus_shift']:.2f} mm → "
        f"300 mm 合焦 {system.image_distance:.2f} mm",
        xy=(system.z[-1], -9.0),
        xytext=(-150, -34),
        textcoords="offset points",
        fontsize=7,
        arrowprops=dict(arrowstyle="->", lw=0.7),
    )

    fig.suptitle("Cooke 50 mm F/5 光路图（自研 tracer）", fontsize=12)
    savefig(fig, "layout/fig_layout.png")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())