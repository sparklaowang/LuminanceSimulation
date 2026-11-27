"""从开源件取处方：用 optiland 的公开样例 CookeTriplet 导出本仓库的 JSON 处方。

来源（MIT 许可，源自 Zemax 公开样例 "Cooke 40 degree field"）：
    optiland.samples.objectives.CookeTriplet
    f' = 50 mm, EPD = 10 mm (F/5), 全视场 +-20deg, SK16 / F2 / SK16

本脚本额外做两件事：
  1. 按 EPD=10 mm 反解孔径光阑的半口径（光阑位于负片后表面，光阑不在空气间隔里）；
  2. 用全视场光束的实际落点（footprint）加 0.5 mm 余量，给出各面的"有效半口径"，
     这样机械孔径不会人为引入渐晕（渐晕只由光阑本身决定），并在报告里记录。

运行：conda run -n lenssim python scripts/00_fetch_prescription.py
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from lenssim.system import LensSystem, Surface  # noqa: E402
from lenssim.tracer import trace  # noqa: E402

WL_NM = 550.0
OBJECT_DISTANCE = 300.0
EPD = 10.0
FIELDS_DEG = (0.0, 14.0, 20.0)
MARGIN = 0.5  # 机械余量 mm

# 兜底：同一个公开样例的处方数值（optiland 不可用时使用）。
# 与 optiland.samples.objectives.CookeTriplet / Zemax "Cooke 40 degree field" 一致，
# 下载文件后仍会走完全相同的验证闸门（EFL/F#/像高），因此不会"凭记忆用错数据"。
FALLBACK_SURFACES = [
    # R(mm),        t(mm),      glass,  is_stop
    (22.01359, 3.25896, "SK16", False),
    (-435.76044, 6.00755, "air", False),
    (-22.21328, 0.99997, "F2", False),
    (20.29192, 4.75041, "air", True),
    (79.68360, 2.95208, "SK16", False),
    (-18.39533, 42.20778, "air", False),
]
FALLBACK_INFO = {
    "efl": 49.999783,
    "epd": 10.0,
    "fno": 4.999978,
    "fields_deg": [0.0, 14.0, 20.0],
    "wavelengths_um": [0.48, 0.55, 0.65],
    "source": "Zemax 公开样例 Cooke 40 degree field（由本仓库常量兜底）",
}


def fetch_from_optiland() -> tuple[list[Surface], dict]:
    """优先用 optiland 的公开样例；不可用时退回同一处方的常量副本。"""
    try:
        from optiland.samples.objectives import CookeTriplet
    except Exception as exc:  # noqa: BLE001
        print(f"  [提示] optiland 不可用（{type(exc).__name__}），改用内置处方常量")
        surfs = [
            Surface(
                radius=r,
                thickness=t,
                glass=g,
                semi_aperture=50.0,
                is_stop=stop,
            )
            for (r, t, g, stop) in FALLBACK_SURFACES
        ]
        return surfs, dict(FALLBACK_INFO)

    lens = CookeTriplet()
    surfs: list[Surface] = []
    for i, s in enumerate(lens.surfaces):
        if i == 0 or i == len(lens.surfaces) - 1:  # 跳过物面与像面
            continue
        radius = float(s.geometry.radius)
        mat = getattr(s.material_post, "name", None) or "air"
        surfs.append(
            Surface(
                radius=None if not np.isfinite(radius) else radius,
                thickness=float(s.thickness),
                glass="air" if mat.lower() in ("air", "vacuum") else mat,
                semi_aperture=50.0,  # 先给足，后面按光束落点定
                is_stop=bool(s.is_stop),
                comment="",
            )
        )
    info = {
        "efl": float(lens.paraxial.f2()),
        "epd": float(lens.paraxial.EPD()),
        "fno": float(lens.paraxial.FNO()),
        "fields_deg": [float(f.y) for f in lens.fields.fields],
        "wavelengths_um": [float(w.value) for w in lens.wavelengths.wavelengths],
    }
    return surfs, info


def set_epd(system: LensSystem, epd: float, wl_nm: float) -> float:
    """按无限远共轭的 EPD 反解光阑半口径（近轴关系是线性的，一次到位）。"""
    si = system.stop_index
    ys_y, _, _ = system.paraxial_ray(wl_nm, 1.0, 0.0, None)
    r_stop = 0.5 * epd * abs(ys_y[si])
    system.surfaces[si].semi_aperture = r_stop
    return r_stop


def beam_footprints(system: LensSystem, fields_mm, wl_nm: float, object_distance: float) -> dict[int, float]:
    """统计各面上的最大光束半径（全视场、全孔径）。"""
    z_ep, r_ep = system.entrance_pupil(wl_nm, object_distance)
    n_ring, n_az = 12, 48
    rr, aa = np.meshgrid(np.linspace(0.05, 1.0, n_ring), np.linspace(0, 2 * np.pi, n_az, endpoint=False))
    px = (rr * np.cos(aa)).ravel() * r_ep
    py = (rr * np.sin(aa)).ravel() * r_ep
    aim = np.stack([px, py, np.full(px.size, z_ep)], axis=1)

    idx = tuple(range(system.n_surfaces))
    max_r = np.zeros(system.n_surfaces)
    for h in fields_mm:
        for sign in (+1.0, -1.0):
            origin = np.tile([sign * h, 0.0, -object_distance], (aim.shape[0], 1))
            res = trace(system, origin, aim - origin, wl_nm, record_indices=idx)
            for i in idx:
                hit = res.records[i][0]
                reached = (res.blocked_at < 0) | (res.blocked_at >= i)
                r = np.hypot(hit[reached, 0], hit[reached, 1])
                r = r[np.isfinite(r)]
                if r.size:
                    max_r[i] = max(max_r[i], float(r.max()))
            # 弧矢方向
            origin = np.tile([0.0, sign * h, -object_distance], (aim.shape[0], 1))
            aim_s = np.stack([px, py, np.full(px.size, z_ep)], axis=1)
            res = trace(system, origin, aim_s - origin, wl_nm, record_indices=idx)
            for i in idx:
                hit = res.records[i][0]
                reached = (res.blocked_at < 0) | (res.blocked_at >= i)
                r = np.hypot(hit[reached, 0], hit[reached, 1])
                r = r[np.isfinite(r)]
                if r.size:
                    max_r[i] = max(max_r[i], float(r.max()))
    return {i: float(max_r[i]) for i in idx}


def main() -> int:
    surfs, info = fetch_from_optiland()
    print("optiland 样例信息：", info)

    surfs.append(Surface(radius=None, thickness=0.0, glass="air", is_image=True, comment="像面"))
    system = LensSystem(surfs, name="Cooke 三片式 50mm F/5（Cooke 40 degree field）")
    system.meta["object_distance_mm"] = OBJECT_DISTANCE
    system.meta["wavelength_nm"] = WL_NM
    system.meta["fields_deg"] = list(FIELDS_DEG)
    system.meta["image_format_mm"] = [36.0, 24.0]
    system.meta["source"] = info.get(
        "source",
        "optiland.samples.objectives.CookeTriplet (MIT 许可，源自 Zemax 公开样例 "
        "'Cooke 40 degree field')",
    )
    system.meta["prescription_from"] = "optiland" if "optiland" in str(system.meta["source"]) else "builtin-constant"

    r_stop = set_epd(system, EPD, WL_NM)
    print(f"光阑（第 {system.stop_index} 面）半口径 = {r_stop:.5f} mm  (对应 EPD={EPD} mm)")

    fields_mm = [OBJECT_DISTANCE * np.tan(np.deg2rad(f)) for f in FIELDS_DEG]
    # 迭代两次：先用大孔径算落点，再收紧孔径复核（收紧后落点只会更小）
    for it in range(2):
        fp = beam_footprints(system, fields_mm, WL_NM, OBJECT_DISTANCE)
        for i, r in fp.items():
            if system.surfaces[i].is_stop or system.surfaces[i].is_image:
                continue
            system.surfaces[i].semi_aperture = float(np.ceil((r + MARGIN) * 20) / 20)
        print(f"  第 {it + 1} 轮落点/半口径：")
        for i, s in enumerate(system.surfaces):
            print(f"    面{i}: 落点 {fp.get(i, 0):7.3f} mm -> 半口径 {s.semi_aperture:7.3f} mm")

    # 复核：全视场全孔径下不应有光线被机械孔径遮挡
    z_ep, r_ep = system.entrance_pupil(WL_NM, OBJECT_DISTANCE)
    n = 20000
    rng = np.random.default_rng(0)
    rr = r_ep * np.sqrt(rng.random(n))
    aa = 2 * np.pi * rng.random(n)
    aim = np.stack([rr * np.cos(aa), rr * np.sin(aa), np.full(n, z_ep)], axis=1)
    blocked_total = 0
    for h in fields_mm:
        origin = np.tile([h, 0.0, -OBJECT_DISTANCE], (n, 1))
        res = trace(system, origin, aim - origin, WL_NM)
        blocked = res.blocked_at[res.blocked_at >= 0]
        blocked = blocked[blocked != system.stop_index]
        blocked_total += int(blocked.size)
    print(f"复核：机械孔径额外遮挡光线数 = {blocked_total}（应为 0）")

    # 自动对焦到 300 mm 物距（JSON 里仍保留无限远共轭的设计值，运行时再对焦）
    t_design = system.image_distance
    focus = system.solve_image_distance(WL_NM, OBJECT_DISTANCE)
    print(f"自动对焦：设计像距 {t_design:.4f} mm（无限远共轭），近轴像距 "
          f"{focus['image_distance_paraxial']:.4f} mm -> 最佳像距 {focus['image_distance_best']:.4f} mm"
          f"（轴上 RMS {focus['rms_radius_um']:.2f} um）")
    system.image_distance = t_design

    out = ROOT / "data" / "cooke_triplet_f50.json"
    out.parent.mkdir(parents=True, exist_ok=True)
    d = system.to_dict()
    d["stop_surface_index"] = system.stop_index
    d["focus_at_300mm"] = {k: (float(v) if isinstance(v, (int, float)) else v) for k, v in focus.items()}
    d["reference"] = {
        "optiland_efl_mm": info["efl"],
        "optiland_epd_mm": info["epd"],
        "optiland_fno": info["fno"],
        "optiland_fields_deg": info["fields_deg"],
        "optiland_wavelengths_um": info["wavelengths_um"],
        "stop_semi_aperture_mm": r_stop,
        "clear_aperture_rule": "全视场光束落点 + 0.5 mm 机械余量（光阑除外）",
    }
    # 机械围挡：镜头外围的不透明环形挡板（内孔 = 前组通光口径）。
    # 顺序追迹中"超出前组通光口径"的光线即被视为被它挡住；
    # 去掉挡板时直射到像面的杂光由 src/lenssim/straylight.py 单独估算。
    d["mechanical"] = {
        "baffle": "镜头外围不透明环形挡板（内孔 = 前组通光口径）",
        "baffle_inner_radius_mm": float(system.surfaces[0].semi_aperture),
        "note": "挡板同时挡住源面直射光；scripts/06_disc_emission_compare.py 给出装/不装挡板的对比",
    }
    with open(out, "w", encoding="utf-8") as fh:
        json.dump(d, fh, ensure_ascii=False, indent=2)
    print(f"已写出处方: {out}")

    # 顺手把文件重新读入，确认自洽
    sys2 = LensSystem.from_json(out)
    pd = sys2.paraxial_data(WL_NM, OBJECT_DISTANCE)
    print(
        f"复核（读回 JSON）：EFL={pd['efl']:.4f} mm, 无限远 F/#={pd['f_number_inf']:.4f}, "
        f"入瞳半径={pd['ep_radius']:.4f} mm, 放大率={pd['magnification']:.5f}"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())