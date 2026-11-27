"""自研引擎 vs optiland 0.6.3：近场四光源场景对拍（逐光线 + 照度图 + 光线图）。

用法： python scripts/08_optiland_compare.py [每组光线数，默认 3e5]
"""

from __future__ import annotations

import json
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

from lenssim.detector import Detector  # noqa: E402
from lenssim.scene import load_scene  # noqa: E402
from lenssim.system import LensSystem  # noqa: E402
from lenssim.tracer_numba import NumbaTracer  # noqa: E402

N = int(float(sys.argv[1])) if len(sys.argv) > 1 else 300_000
BIN = 0.25
CFG = ROOT / "configs" / "scene_near_field.yaml"
WL = 550.0


# ------------------------------------------------------------------ 系统
def build_optiland(ours: LensSystem, object_distance: float | None = None) -> Optic:
    """按自研处方逐面重建 optiland 系统（含机械半口径与光阑），保证几何一一对应。

    object_distance 给定时把物面放在该距离（用于 draw()，因为 optiland 不接受无限远物面画图）。
    """
    o = Optic()
    o.surfaces.add(index=0, thickness=(float("inf") if object_distance is None else float(object_distance)))
    for i, s in enumerate(ours.surfaces[:-1]):
        o.surfaces.add(index=i + 1,
                       radius=(float("inf") if s.is_plane else float(s.radius)),
                       thickness=float(s.thickness),
                       material=(s.glass or "air"),
                       is_stop=bool(s.is_stop))
        # 注意：`add(..., semi_aperture=...)` 会被 optiland 静默忽略，必须直接赋值。
        # 但实测表明 `Optic.surfaces.trace(rays)` **不做机械口径裁剪**（alive 恒为 100%），
        # 所以口径只影响 draw() 的画法，不影响逐光线对拍。
        o.surfaces[i + 1].semi_aperture = float(s.semi_aperture)
    o.surfaces.add(index=len(ours.surfaces))
    o.wavelengths.add(WL / 1000.0, is_primary=True)
    try:  # draw() 需要知道光瞳大小；EPD=10 mm 与设计一致（等价于光阑半口径 3.8009）
        o.set_aperture(aperture_type="EPD", value=10.0)
    except Exception:  # noqa: BLE001
        pass
    try:
        o.fields.set_type("object_height")
        for y in (0.0, 8.0, -8.0):
            o.fields.add(y=y)
    except Exception:  # noqa: BLE001
        pass
    return o


def optiland_trace(o: Optic, org: np.ndarray, d: np.ndarray):
    n = org.shape[0]
    rays = OR.RealRays(org[:, 0:1], org[:, 1:2], org[:, 2:3],
                       d[:, 0:1], d[:, 1:2], d[:, 2:3],
                       np.ones((n, 1)), np.full((n, 1), WL / 1000.0))
    out = o.surfaces.trace(rays)
    return np.asarray(out.x)[:, -1], np.asarray(out.y)[:, -1]


def new_det() -> Detector:
    return Detector(x_limits=(-18.0, 18.0), y_limits=(-12.0, 12.0), bin_size=BIN)


def center(E: np.ndarray, xs: np.ndarray, ys: np.ndarray, r: float = 1.2) -> float:
    X, Y = np.meshgrid(xs, ys)
    return float(E[np.hypot(X, Y) <= r].mean())


# ------------------------------------------------------------------ 主流程
scene = load_scene(CFG, overrides={"simulation": {"rays": 1000}})
sysm = scene.system_at_receiver("sensor_135")
opt = build_optiland(sysm)
pd = sysm.paraxial_data(WL, 60.0)
det = new_det()
xs, ys = det.centers_x, det.centers_y
nb = NumbaTracer(sysm, scene.baffles)
z_ep, r_ep = sysm.entrance_pupil(WL, 60.0)

print(f"像距 {sysm.image_distance:.4f} mm | m={pd['magnification']:.5f} | "
      f"像面 z={sysm.z[-1]:.4f} | 每组 {N:,} 条 | 像元 {BIN} mm")

rows: list[dict] = []
maps: dict[str, dict[str, np.ndarray]] = {}
for run in scene.runs:
    name = run["label"]
    src = scene.build_source(run["source"], sysm)
    rng = np.random.default_rng(2024)
    org, dirs, w = src.sample(N, z_ep, r_ep, rng, n_total=N)

    res = nb.trace(org, dirs, np.full(N, WL))
    xo, yo = optiland_trace(opt, org, dirs)
    alive, ok_o = res.alive, np.isfinite(xo) & np.isfinite(yo)
    both = alive & ok_o

    d_um = np.hypot(res.hit[both, 0] - xo[both], res.hit[both, 1] - yo[both]) * 1e3

    d_ours, d_gate, d_own = new_det(), new_det(), new_det()
    d_ours.accumulate(res.hit[alive, 0], res.hit[alive, 1], w[alive])
    # 相同口径：用 optiland 的落点 + 自研的 alive 掩码 → 只反映追迹位置差异
    d_gate.accumulate(xo[both], yo[both], w[both])
    # optiland 自身口径：它不裁机械口径，能过的光线更多
    d_own.accumulate(xo[ok_o], yo[ok_o], w[ok_o])
    E_ours, E_same, E_own = d_ours.irradiance(), d_gate.irradiance(), d_own.irradiance()
    maps[name] = {"ours": E_ours, "same": E_same, "own": E_own}

    rel = 100.0 * np.sqrt(np.mean((E_ours - E_same) ** 2)) / max(E_ours.mean(), 1e-30)
    rows.append({
        "source": name,
        "alive_ours_pct": 100.0 * alive.mean(),
        "alive_opt_pct": 100.0 * ok_o.mean(),
        "both_pct": 100.0 * both.mean(),
        "d_max_um": float(d_um.max()) if d_um.size else float("nan"),
        "d_rms_um": float(np.sqrt(np.mean(d_um ** 2))) if d_um.size else float("nan"),
        "E_center_ours": center(E_ours, xs, ys),
        "E_center_same": center(E_same, xs, ys),
        "E_center_own": center(E_own, xs, ys),
        "P_ours": float(d_ours.total_power()),
        "P_same": float(d_gate.total_power()),
        "P_own": float(d_own.total_power()),
        "rel_rms_same_pct": float(rel),
    })
    print(f"{name:16s} alive 自研 {100*alive.mean():5.1f}% / opti {100*ok_o.mean():5.1f}% → 共同 {100*both.mean():5.1f}%"
          f" | Δhit max {rows[-1]['d_max_um']:.2e} µm"
          f" | E中 {rows[-1]['E_center_ours']:.4e} vs 同口径 {rows[-1]['E_center_same']:.4e}"
          f" vs 自身口径 {rows[-1]['E_center_own']:.4e} W/m²")

# ------------------------------------------------------------------ C：optiland 原生非序列
nsq = {"ok": False, "detail": "未尝试"}
try:
    import optiland.nonsequential as NS

    sc = NS.sequential_to_nonsequential(opt, num_rays=20000,
                                        detector_width=36.0, detector_height=24.0,
                                        detector_pixels=(144, 96),
                                        beam_diameter=400.0, half_angle_deg=15.0)
    r = sc.trace(num_rays=20000)
    nsq = {"ok": True, "detectors": list(sc.detector_names),
           "result": type(r).__name__, "detail": "NSQScene.trace 返回成功"}
    print("NSQ 原生:", nsq)
except Exception as exc:  # noqa: BLE001
    nsq = {"ok": False, "detail": f"{type(exc).__name__}: {exc}"}
    print("NSQ 原生失败:", nsq["detail"])

# ------------------------------------------------------------------ 图 1：optiland 光线图
try:
    opt_draw = build_optiland(sysm, object_distance=60.0)   # 物面放在 60 mm，draw 才认
    ret = opt_draw.draw(fields="all", wavelengths="primary", num_rays=5, projection="YZ",
                        show_apertures=True, figsize=(10, 3.8), show=False)
    fig_opt = ret[0] if isinstance(ret, tuple) else plt.gcf()
    fig_opt.suptitle(f"optiland 0.6.3 draw()：Cooke 三片式，物距 60 mm（像距 {sysm.image_distance:.2f} mm）",
                     fontsize=10)
    savefig(fig_opt, "optiland/optiland_compare_layout_optiland.png")
    print("→ results/optiland/optiland_compare_layout_optiland.png")
except Exception as exc:  # noqa: BLE001
    print("optiland draw 失败:", exc)

# ------------------------------------------------------------------ 图 2：我们的场景布局
fig, ax = plt.subplots(figsize=(9.2, 4.0))
src_spec = scene.sources["disc_lambertian"]
r_src, z_src = float(src_spec["diameter"]) / 2, float(src_spec["z"])
ax.add_patch(plt.Rectangle((z_src - 1.5, -r_src), 3.0, 2 * r_src, color="C1", alpha=0.8))
ax.annotate(f"Ø{2*r_src:.0f} mm 朗伯盘 @ z={z_src:.0f} mm", xy=(z_src, r_src * 0.6),
            xytext=(8, 0), textcoords="offset points", fontsize=8, color="C1", va="center")
rn = float(scene.baffles[0].r_inner)
for y0, y1 in ((-300, -rn), (rn, 300)):
    ax.plot([0, 0], [y0, y1], color="k", lw=8, solid_capstyle="butt")
ax.annotate(f"Ø600 挡板（内孔 r={rn:.2f}）", xy=(0, 120), xytext=(10, 0), textcoords="offset points",
            fontsize=8, rotation=90, va="center")
for i, s in enumerate(sysm.surfaces[:-1]):
    if s.is_plane:
        continue
    R, zv = float(s.radius), float(sysm.z[i])
    hmax = float(s.semi_aperture)
    h = np.linspace(-hmax, hmax, 80)
    sag = R - np.sign(R) * np.sqrt(np.maximum(R ** 2 - h ** 2, 0.0))
    ax.plot(zv + sag, h, color="C0", lw=1.0)
ax.plot([sysm.z[-1], sysm.z[-1]], [-12, 12], color="C3", lw=4)
ax.annotate("36×24 像面", xy=(sysm.z[-1], 14), fontsize=8, color="C3", ha="right")
# 三条示意光线（从源面中心与边缘射向光阑）
for h0 in (0.0, 8.0, -8.0):
    ax.plot([z_src, 0.0], [h0, h0 * 0.16], color="C2", lw=0.7, alpha=0.9)
ax.set_xlim(-95, sysm.z[-1] + 15)
ax.set_ylim(-215, 215)
ax.set_xlabel("z (mm)")
ax.set_ylabel("y (mm)")
ax.set_title("我们的场景：Ø400 盘中只有 |r|≲8 mm 能进光阑（其余全被挡板挡掉）", fontsize=9)
ax.grid(alpha=0.25)
savefig(fig, "optiland/optiland_compare_layout_ours.png")

# ------------------------------------------------------------------ 图 3：三个口径下的照度图
names = [r["source"] for r in rows]
ext = [-18, 18, -12, 12]
fig, axes = plt.subplots(len(names), 3, figsize=(12.6, 2.9 * len(names)),
                         layout="constrained", squeeze=False)
for i, nm in enumerate(names):
    A, B, C = maps[nm]["ours"], maps[nm]["same"], maps[nm]["own"]
    cands = [M[M > 0] for M in (A, B, C) if np.any(M > 0)]
    lo = float(np.percentile(np.concatenate(cands), 2)) * 0.9
    hi = float(np.percentile(np.concatenate(cands), 99)) * 1.05
    for j, (M, key) in enumerate(((A, "ours"), (B, "same"), (C, "own"))):
        ttl = {"ours": "自研（numba）", "same": "optiland 落点 + 自研口径",
               "own": "optiland 自身口径（不裁机械口径）"}[key]
        im = axes[i][j].imshow(M, origin="lower", extent=ext, cmap="inferno",
                               vmin=lo, vmax=max(hi, lo * 1.0001))
        axes[i][j].set_title(f"{nm} · {ttl}\n框内均值 {M[6:-6, 9:-9].mean():.3e} W/m²", fontsize=8)
        fig.colorbar(im, ax=axes[i][j], fraction=0.046)
        if j == 0:
            axes[i][j].set_ylabel("y (mm)", fontsize=8)
savefig(fig, "optiland/optiland_compare_maps.png")

# ------------------------------------------------------------------ 图 4：中心行剖线
fig, axes = plt.subplots(1, len(names), figsize=(4.3 * len(names), 3.5), layout="constrained")
for ax, nm in zip(np.atleast_1d(axes), names):
    for key, lab, ls in (("ours", "自研", "-"), ("same", "optiland 相同口径", "--"),
                         ("own", "optiland 自身口径", ":")):
        ax.plot(xs, maps[nm][key][maps[nm][key].shape[0] // 2], ls, lw=1.1, label=lab)
    ax.set_title(nm, fontsize=9)
    ax.set_xlabel("x (mm)")
    ax.set_yscale("log")
    ax.grid(alpha=0.3, which="both")
    ax.legend(fontsize=7)
np.atleast_1d(axes)[0].set_ylabel("E (W/m²)")
savefig(fig, "optiland/optiland_compare_profile.png")

# ------------------------------------------------------------------ 报告
out = {"lens": {"image_distance_mm": sysm.image_distance,
                "magnification": float(pd["magnification"]),
                "image_plane_z_mm": float(sysm.z[-1])},
       "rays_per_source": N, "bin_mm": BIN, "rows": rows, "nsq": nsq}
(ROOT / "results" / "optiland" / "optiland_compare.json").write_text(
    json.dumps(out, ensure_ascii=False, indent=2), encoding="utf-8")

md = ["# 自研引擎 vs optiland 0.6.3：近场四光源对拍\n",
      f"- 镜头：Cooke 三片式，物距 60 mm，像距 **{sysm.image_distance:.4f} mm**，"
      f"m = {pd['magnification']:.5f}，像面 z = {sysm.z[-1]:.3f} mm",
      f"- 每组 {N:,} 条光线，像元 {BIN} mm；两组结果共用同一批抽样光线与同一个探测器\n",
      "| 光源 | 自研 alive | optiland alive | 共同 alive | Δ落点 max | Δ rms | "
      "E中心(自研) | E中心(opti同口径) | E中心(opti自身口径) | 功率(自研) | 功率(opti同口径) | 图相对差 |",
      "|---|---|---|---|---|---|---|---|---|---|---|"]
for r in rows:
    md.append(f"| {r['source']} | {r['alive_ours_pct']:.1f}% | {r['alive_opt_pct']:.1f}% | "
              f"{r['both_pct']:.1f}% | {r['d_max_um']:.1e} µm | {r['d_rms_um']:.1e} µm | "
              f"{r['E_center_ours']:.4e} | {r['E_center_same']:.4e} | {r['E_center_own']:.4e} | "
              f"{r['P_ours']:.3e} | {r['P_same']:.3e} | {r['rel_rms_same_pct']:.2f}% |")
md += ["\n## optiland 原生非序列（NSQ）",
       f"- `sequential_to_nonsequential` + `NSQScene.trace`：**{'成功' if nsq['ok'] else '失败'}**"
       f" —— {nsq['detail']}"]
md += ["\n## 图",
       "- `optiland_compare_layout_optiland.png`：optiland 自己的 `draw()` 光线图",
       "- `optiland_compare_layout_ours.png`：我们的近场物理布局（Ø400 盘 + Ø600 挡板）",
       "- `optiland_compare_maps.png`：三种口径下的照度图",
       "- `optiland_compare_profile.png`：过中心行剖线"]
(ROOT / "results" / "optiland" / "optiland_compare.md").write_text("\n".join(md) + "\n", encoding="utf-8")
print("\n已写出 results/optiland/optiland_compare.{md,json}")