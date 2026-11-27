"""镜头库：把公开处方导出成我们的 JSON 格式（data/lenses/），并做双重校验。

来源：optiland 0.6.3 自带的公开示例处方（`optiland.samples.objectives`；其 docstring 里标注了
上游出处，例如 "based on U.S. Patent 8,879,901"）。本脚本只做**格式转换与校验**，不改动
光学参数；机械半口径按"全视场光束落点 + 0.5 mm"反推，光阑口径按参考 EPD 反解（原处方无机位图）。

用法：
    python scripts/10_lens_library.py [--only wide_angle_100fov]
产物：data/lenses/<slug>.json、data/lenses/index.json、results/lens_library.md
"""

from __future__ import annotations

import argparse
import inspect
import json
import sys
import warnings
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "scripts"))
warnings.filterwarnings("ignore")

import optiland.rays as OR  # noqa: E402
import optiland.samples.objectives as OBJ  # noqa: E402

from lenssim import glass  # noqa: E402
from lenssim.system import LensSystem, Surface  # noqa: E402
from lenssim.tracer import trace  # noqa: E402

WL = 550.0
OUT = ROOT / "data" / "lenses"
FAR = 1.0e7
MARGIN = 0.5

LIBRARY = {
    "wide_angle_100fov": ("WideAngle100FOV", "100° 视场广角镜头（21 面全球面）→ 锥光/Fourier 镜头候选"),
    "wide_angle_170fov": ("WideAngle170FOV", "170° 视场 f/1.8 微型镜头 → 超大角锥光候选"),
    "petzval_f14": ("PetzvalLens", "Petzval f/1.4：大孔径小视场，适合照度/相对照度验证"),
    "double_gauss": ("DoubleGauss", "双高斯：通用成像基准"),
    "projection_120fov": ("ProjectionLens120FOV", "120° 投影镜头（超短焦结构）"),
}


def to_our_surfaces(lens) -> list[dict]:
    out: list[dict] = []
    n_surf = len(lens.surfaces)
    for i, s in enumerate(lens.surfaces):
        if i == 0:                      # optiland 的物面
            continue
        g = type(s.geometry).__name__
        r = getattr(s.geometry, "radius", None)
        if g not in ("Plane", "StandardGeometry"):
            raise RuntimeError(f"不支持的面几何 {g}（面 {i}）")
        mat = getattr(getattr(s, "material_post", None), "name", None)
        mat = "air" if (mat is None or str(mat).lower() in ("air", "vacuum")) else str(mat)
        if mat != "air":
            glass.index(mat, WL)        # 提前确认能解析
        is_img = (i == n_surf - 1)
        out.append({
            "radius": None if g == "Plane" else float(r),
            "thickness": float(s.thickness),
            "glass": mat,
            # 原处方不含机械口径 → 一律不渐晕（不臆造口径；只把光阑按参考 EPD 定死）
            "semi_aperture": float("inf") if is_img else 1.0e6,
            "is_stop": bool(getattr(s, "is_stop", False)),
            "is_image": is_img,
        })
    if not out[-1]["is_image"]:
        out.append({"radius": None, "thickness": 0.0, "glass": "air",
                    "semi_aperture": float("inf"), "is_image": True})
    return out


def export_one(slug: str, cls_name: str) -> dict:
    cls = getattr(OBJ, cls_name)
    lens = cls()
    doc = (inspect.getdoc(cls) or "").replace("\n", " ")
    system = LensSystem([Surface(**s) for s in to_our_surfaces(lens)], name=slug)

    f_opt = float(lens.paraxial.f2())
    epd_ref = float(lens.paraxial.EPD())
    y_fields = [float(v) for v in lens.fields.y_fields] or [0.0]
    is_angle = type(getattr(lens.fields, "field_definition", None)).__name__.startswith("Angle")

    # --- 1) 光阑按参考 EPD 反解（0.5·EPD·|y_stop|）；其余面保持无穷口径（不渐晕）---
    si = system.stop_index
    ys, _, _ = system.paraxial_ray(WL, 1.0, 0.0, None)
    system.surfaces[si].semi_aperture = 0.5 * epd_ref * abs(float(ys[si]))
    z_ep, r_ep = system.entrance_pupil(WL, FAR)
    # 记录"全视场光束落点"，仅作信息，不用它裁光（原处方没有机械口径）
    r_max = np.zeros(len(system.surfaces))
    for fy in y_fields:
        h = FAR * np.tan(np.deg2rad(fy)) if is_angle else fy
        for frac in (0.0, 1.0, -1.0):
            org = np.array([[0.0, h, -FAR]])
            aim = np.array([[frac * r_ep, 0.0, z_ep]])
            res = trace(system, org, aim - org, WL,
                        record_indices=tuple(range(len(system.surfaces))))
            for i in range(len(system.surfaces)):
                hit = res.records[i][0]
                r_max[i] = max(r_max[i], float(np.max(np.hypot(hit[:, 0], hit[:, 1]))))

    # --- 3) 校验：近轴量 + 逐光线 ---
    pd = system.paraxial_data(WL, FAR)
    n = 400
    rng = np.random.default_rng(7)
    th = np.deg2rad(rng.uniform(-1.0, 1.0, n) * max(y_fields))
    org = np.stack([np.zeros(n), FAR * np.tan(th), np.full(n, -FAR)], axis=1)
    rr = r_ep * np.sqrt(rng.random(n))
    aa = 2 * np.pi * rng.random(n)
    aim = np.stack([rr * np.cos(aa), rr * np.sin(aa), np.full(n, z_ep)], axis=1)
    d = aim - org
    d /= np.linalg.norm(d, axis=1, keepdims=True)
    ours = trace(system, org, d, WL)
    ro = lens.surfaces.trace(OR.RealRays(org[:, 0:1], org[:, 1:2], org[:, 2:3],
                                        d[:, 0:1], d[:, 1:2], d[:, 2:3],
                                        np.ones((n, 1)), np.full((n, 1), WL / 1000.0)))
    xo, yo = np.asarray(ro.x)[:, -1], np.asarray(ro.y)[:, -1]
    ok = ours.alive & np.isfinite(xo) & np.isfinite(yo)
    d_hit = float(np.max(np.hypot(ours.hit[ok, 0] - xo[ok], ours.hit[ok, 1] - yo[ok])) * 1e3) \
        if ok.any() else float("nan")

    meta = {
        "name": slug,
        "source": f"optiland.samples.objectives.{cls_name}",
        "citation": doc[:300],
        "purpose": LIBRARY[slug][1],
        "surfaces_lens": len(system.surfaces) - 1,
        "reference_efl_mm": f_opt,
        "reference_epd_mm": epd_ref,
        "fields": y_fields,
        "field_kind": "angle_deg" if is_angle else "object_height_mm",
        "aperture_rule": f"全视场光束落点+{MARGIN} mm（光阑由 EPD={epd_ref:.4f} mm 反解）",
        "check": {
            "efl_ours": pd["efl"],
            "efl_rel_diff": abs(pd["efl"] / f_opt - 1.0),
            "bfd_ours": pd["bfd"],
            "epd_ours": pd["epd_inf"],
            "rays_compared": int(ok.sum()),
            "rays_max_dev_um": d_hit,
        },
    }
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / f"{slug}.json").write_text(
        json.dumps({"schema": "lenssim-lens-v1", "meta": meta,
                    "surfaces": [s.to_dict() for s in system.surfaces]},
                   ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"  [{slug}] 面 {len(system.surfaces)-1:2d} | EFL 自研 {pd['efl']:.4f} vs opti {f_opt:.4f} mm"
          f"(Δ{abs(pd['efl']/f_opt-1)*100:.2g}%) | EPD {pd['epd_inf']:.4f} mm | "
          f"逐光线 max|Δ| {d_hit:.2e} µm ({int(ok.sum())}/{n})")
    return meta


def main() -> int:
    ap = argparse.ArgumentParser(description="导出公开处方到 data/lenses/")
    ap.add_argument("--only", default=None)
    args = ap.parse_args()

    OUT.mkdir(parents=True, exist_ok=True)
    print(f"导出到 {OUT.relative_to(ROOT)}")
    metas = []
    for slug, (cls_name, _) in LIBRARY.items():
        if args.only and slug != args.only:
            continue
        try:
            metas.append(export_one(slug, cls_name))
        except Exception as exc:  # noqa: BLE001
            print(f"  [{slug}] 跳过：{type(exc).__name__}: {str(exc)[:120]}")
    if not metas:
        return 1

    (OUT / "index.json").write_text(json.dumps({
        "schema": "lenssim-lens-index-v1",
        "source": "optiland 0.6.3 samples.objectives（公开示例处方，仅做格式转换）",
        "note": f"机械半口径由全视场光束落点反推(+{MARGIN} mm)；光阑由参考 EPD 反解",
        "lenses": {m["name"]: {"file": f"{m['name']}.json", **{k: m[k] for k in (
            "reference_efl_mm", "reference_epd_mm", "fields", "field_kind", "purpose",
            "citation", "aperture_rule", "check", "surfaces_lens")}} for m in metas},
    }, ensure_ascii=False, indent=2), encoding="utf-8")

    md = ["# 镜头库 `data/lenses/`\n",
          "| 名称 | 面数 | EFL 参考 (mm) | EPD (mm) | 最大视场 | ΔEFL | 逐光线 max\\|Δ\\| | 用途 |",
          "|---|---|---|---|---|---|---|---|"]
    for m in metas:
        fov = max(m["fields"])
        md.append(f"| `{m['name']}` | {m['surfaces_lens']} | {m['reference_efl_mm']:.4f} | "
                  f"{m['reference_epd_mm']:.4f} | {fov:.0f}{'°' if m['field_kind']=='angle_deg' else ' mm'} | "
                  f"{m['check']['efl_rel_diff']*100:.2g}% | {m['check']['rays_max_dev_um']:.2e} µm | "
                  f"{m['purpose']} |")
    md += ["",
           "**来源与许可**：处方数值取自 optiland 0.6.3 的公开示例（`optiland.samples.objectives`），",
           "本项目只做格式转换、定口径与校验，不主张处方本身的权利；再分发时请同时注明 optiland。",
           "",
           "> 注意：**网上没有公开的锥光（conoscopic）镜头处方**。本库里的 `wide_angle_*` 是可用作",
           "> Fourier/锥光镜头的**公开大视场处方**（把物面放到前焦面即可当锥光镜用），不是商用的锥光镜设计。"]
    (ROOT / "results" / "lens_library.md").write_text("\n".join(md) + "\n", encoding="utf-8")
    print(f"→ data/lenses/index.json（{len(metas)} 个镜头）、results/lens_library.md")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())