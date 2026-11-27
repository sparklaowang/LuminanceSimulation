"""把各步骤的 JSON 汇总拼成一份可读的 results/report.md（数值 + 图）。

运行：conda run -n lenssim python scripts/05_make_report.py
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
RES = ROOT / "results"
sys.path.insert(0, str(ROOT / "src"))

from lenssim import analysis  # noqa: E402
from lenssim.system import LensSystem  # noqa: E402
from lenssim.tracer import TraceSystem  # noqa: E402

WL, OD = 550.0, 300.0


def load(name: str) -> dict:
    p = RES / name
    if not p.exists():
        return {}
    with open(p, "r", encoding="utf-8") as fh:
        return json.load(fh)


def fmt_sci(v, nd=2, unit=""):
    if v is None:
        return "—"
    try:
        return f"{float(v):.{nd}e}{unit}"
    except Exception:  # noqa: BLE001
        return f"{v}{unit}"


def fmt(v, nd=4, unit=""):
    if v is None:
        return "—"
    if isinstance(v, (int,)) and not isinstance(v, bool):
        return f"{v}{unit}"
    try:
        return f"{float(v):.{nd}f}{unit}"
    except Exception:  # noqa: BLE001
        return f"{v}{unit}"


def main() -> int:
    ps = load("point_source/point_source_summary.json")
    ar = load("area_source/area_source_summary.json")
    vr = RES / "validation_report.md"

    L: list[str] = []
    L.append("# 像面照度仿真结果报告\n")
    L.append("Cooke 三片式 50 mm F/5（NA=0.1 口径、135 幅面）在 300 mm 工作距下对点光源与朗伯面光源成像。\n")

    L.append("## 1. 系统与工作点\n")
    sysm = LensSystem.from_json(ROOT / "data" / "cooke_triplet_f50.json")
    sysm.solve_image_distance(WL, OD)
    pd = sysm.paraxial_data(WL, OD)
    ts = TraceSystem(sysm)
    res20 = ts.spot(WL, OD, field_height=OD * np.tan(np.deg2rad(20.0)), n_pupil=2048, seed=7)
    y20 = abs(float(np.mean(res20.hit[res20.alive, 1])))
    r_airy = analysis.airy_radius_first_zero(WL, pd["na_image_paraxial"])
    L.append("| 量 | 值 |\n|---|---|")
    L.append(f"| 物距（前顶点起算） | {OD:.1f} mm |")
    L.append(f"| 像距（300 mm 合焦，几何最佳焦） | {sysm.image_distance:.4f} mm "
             f"（近轴预测 {pd['image_distance_paraxial']:.4f} mm） |")
    L.append(f"| 放大率 m | {pd['magnification']:.5f} |")
    L.append(f"| EFL / BFD / FFL | {pd['efl']:.4f} / {pd['bfd']:.4f} / {pd['ffl']:.4f} mm |")
    L.append(f"| 主面 z_P1 / z_P2 | {pd['pp1']:.4f} / {pd['pp2']:.4f} mm（相对首面顶点） |")
    L.append(f"| 无限远 F/# / EPD | {pd['f_number_inf']:.4f} / {pd['epd_inf']:.4f} mm |")
    L.append(f"| 入瞳（300 mm 共轭）z / r | {pd['ep_z']:.4f} / {pd['ep_radius']:.4f} mm |")
    L.append(f"| 出瞳 z / r（像面到出瞳） | {pd['xp_z']:.4f} / {pd['xp_radius']:.4f} mm"
             f"（{sysm.z[-1] - pd['xp_z']:.4f} mm） |")
    L.append(f"| 像方 NA′（近轴）/ 工作 F/# | {pd['na_image_paraxial']:.5f} / "
             f"{pd['f_number_working']:.4f} |")
    L.append(f"| Airy 首暗环半径（λ={WL:.0f} nm） | {r_airy:.3f} µm（直径 {2 * r_airy:.3f} µm） |")
    L.append(f"| 20° 视场像高（实测 / \\|m\\|·h） | {y20:.4f} / "
             f"{abs(pd['magnification']) * OD * np.tan(np.deg2rad(20.0)):.4f} mm |")
    L.append(f"| 轴上理论辐照度 πL·sin²u′（L=1） | "
             f"{analysis.on_axis_irradiance_luminance(1.0, pd['na_image_paraxial']):.5e} W/m² |")
    L.append("")

    L.append("## 2. 点光源（合焦）\n")
    if ps:
        L.append("| 量 | 值 |\n|---|---|")
        L.append(f"| 波长 / 光谱 | {ps.get('wavelength_nm')} nm / {ps.get('spectrum')} |")
        L.append(f"| 光线数 | {ps.get('n_rays')} |")
        L.append(f"| 到达像面比例 | {fmt(ps.get('rays_on_image_pct'), 2, ' %')} |")
        L.append(f"| 投向入瞳功率 / 落在视窗内 | {fmt(ps.get('power_source_to_pupil_W'), 6, ' W / ')}"
                 f"{fmt(ps.get('power_on_detector_W'), 6, ' W')} |")
        L.append(f"| 峰值辐照度 | {fmt(ps.get('peak_irradiance_W_per_m2'), 4, ' W/m²')} |")
        L.append(f"| 几何弥散斑 RMS / 最大半径 | {fmt(ps.get('geom_rms_radius_um'), 3, ' µm / ')}"
                 f"{fmt(ps.get('geom_max_radius_um'), 3, ' µm')} |")
        L.append(f"| Airy 首暗环半径 | {fmt(ps.get('airy_radius_um'), 3, ' µm')} |")
        L.append(f"| Airy 半径内几何圈入能量 | {fmt(ps.get('encircled_energy_at_airy_radius_pct'), 1, ' %')} |")
        if ps.get("diffraction_enabled"):
            L.append(f"| 衍射最佳像距（Strehl 最大） | {fmt(ps.get('best_focus_image_distance_mm'), 4, ' mm')}"
                     f"（相对几何最佳焦 {fmt(ps.get('focus_shift_vs_geometric_mm'), 3, ' mm')}） |")
            L.append(f"| Strehl / RMS 波像差 | {fmt(ps.get('strehl'), 3)} / "
                     f"{fmt(ps.get('rms_wavefront_waves'), 3, ' λ')} |")
            L.append(f"| 出瞳反推 Airy 半径 | {fmt(ps.get('airy_radius_from_exit_pupil_um'), 3, ' µm')} |")
        L.append("")
        L.append("![点光源几何](point_source/point_source_geom.png)\n")
        if ps.get("diffraction_enabled"):
            L.append("![点光源衍射](point_source/point_source_diffraction.png)\n")

    L.append("## 3. 朗伯面光源：大面积（充满 135FF 画幅）\n")
    a = (ar or {}).get("case_A", {})
    if a:
        ring = a.get("ring", {})
        rr = ring.get("r_mm") or []
        ri = ring.get("RI") or []
        c4 = ring.get("cos4_image") or []
        c2 = ring.get("cos2_image") or []

        def at(target):
            if not rr:
                return None, None, None
            i = min(range(len(rr)), key=lambda k: abs(rr[k] - target))
            return ri[i] * 100, c4[i] * 100, c2[i] * 100

        ri07, c4_07, c2_07 = at(0.7 * 21.633)
        ri10, c4_10, c2_10 = at(21.633)
        L.append("| 量 | 实测 | 参考 |\n|---|---|---|")
        L.append(f"| 光线数 / 到达像面（总透过率） | {a.get('n_rays')} / "
                 f"{fmt(a.get('rays_alive_pct'), 2, ' %')} | — |")
        L.append(f"| 落在探测器内功率占比 | {fmt(a.get('power_fraction_on_detector_pct'), 2, ' %')} | — |")
        L.append(f"| 轴上辐照度 | {fmt(a.get('E_center_W_per_m2'), 5, ' W/m²')} | "
                 f"{fmt(ar.get('on_axis_theory_W_per_m2'), 5, ' W/m²')}"
                 f"（{fmt(a.get('E_center_over_paraxial_theory_pct'), 2, ' %')}） |")
        L.append(f"| 等效像方 NA′ | {fmt(a.get('na_image_effective_from_E'), 5)} | 近轴 "
                 f"{fmt(ar.get('na_image'), 5)} |")
        L.append(f"| 0.7 视场（15.1 mm）相对照度 | {fmt(ri07, 1, ' %')} | "
                 f"cos⁴={fmt(c4_07, 1, ' %')}，cos²={fmt(c2_07, 1, ' %')} |")
        L.append(f"| 全视场（21.6 mm）相对照度 | {fmt(ri10, 1, ' %')} | "
                 f"cos⁴={fmt(c4_10, 1, ' %')}，cos²={fmt(c2_10, 1, ' %')} |")
        L.append(f"| 画幅内 min/max | {fmt(a.get('frame_min_over_max_pct'), 1, ' %')} | — |")
        s = a.get("small_aperture_check")
        if s and s.get("RI"):
            L.append(f"| 小孔径对照（NA′={fmt(s.get('na_image'), 4)}，光阑 1/5）最外环 RI | "
                     f"{fmt(s['RI'][-1] * 100, 1, ' %')} | cos⁴={fmt(c4_10, 1, ' %')} |")
        L.append("")
        L.append("![大面积源](area_source/area_source_large_map.png)\n")

    L.append("## 4. 朗伯面光源：圆盘（Ø150 mm）\n")
    b = (ar or {}).get("case_B", {})
    if b:
        L.append("| 量 | 值 |\n|---|---|")
        L.append(f"| 光线数 | {b.get('n_rays')} |")
        L.append(f"| 像盘内平均辐照度 | {fmt(b.get('E_inside_W_per_m2'), 5, ' W/m²')}"
                 f"（理论 {fmt(ar.get('on_axis_theory_W_per_m2'), 5, ' W/m²')}，"
                 f"{fmt(b.get('E_inside_over_paraxial_theory_pct'), 2, ' %')}） |")
        L.append(f"| 像盘 50% 半径（实测 / 理论） | {fmt(b.get('image_disc_radius_measured_mm'), 3, ' mm / ')}"
                 f"{fmt(b.get('image_disc_radius_theory_mm'), 3, ' mm')} |")
        L.append(f"| 边缘 10%-90% 过渡宽度 | {fmt(b.get('edge_transition_10_90_um'), 1, ' µm')} |")
        L.append("")
        L.append("![圆盘源](area_source/area_source_disc_map.png)\n")

    L.append("## 5. 圆盘源的发光特性对比与围挡（06_disc_emission_compare.py）\n")
    de = load("disc_emission/disc_emission_summary.json")
    if de:
        lam_d = de["lambertian"]
        nar_d = de["narrow_na001"]
        L.append(f"源：Ø{de['source_diameter_mm']:.0f} mm 圆盘，L={de['radiance']} W/(m²·sr)，"
                 f"位于镜头前 300 mm；镜头前组通光半径 {de['lens_clear_radius_mm']:.2f} mm。\n")
        L.append("| 条件 | 成像分量 | 直射杂光（无围挡） | 直射/成像 功率比 |")
        L.append("|---|---|---|---|")
        L.append(f"| 朗伯发光（全方向） | 中心 {fmt(lam_d['image']['E_center_W_per_m2'], 4, ' W/m²')}，"
                 f"总功率 {fmt_sci(lam_d['image']['power_W'], 2, ' W')}；像盘 R50 "
                 f"{fmt(lam_d['image']['spot'].get('r50_um', 0) / 1000, 2, ' mm')} | "
                 f"中心 {fmt(lam_d['direct']['E_center_W_per_m2'], 4, ' W/m²')}，"
                 f"画幅均值 {fmt(lam_d['direct']['E_mean_W_per_m2'], 4, ' W/m²')}，"
                 f"总功率 {fmt_sci(lam_d['direct']['power_W'], 2, ' W')} | "
                 f"{fmt(lam_d['direct_over_image_power'], 2, '×')} |")
        L.append(f"| 窄发散角 NA=0.01（±{fmt(de['narrow_emission']['half_angle_deg'], 3, '°')}） | "
                 f"中心 {fmt(nar_d['image']['E_center_W_per_m2'], 4, ' W/m²')}，"
                 f"总功率 {fmt_sci(nar_d['image']['power_W'], 2, ' W')}；光斑 R50 "
                 f"{fmt(nar_d['image']['spot'].get('r50_um', 0), 0, ' µm')}、R80 "
                 f"{fmt(nar_d['image']['spot'].get('r80_um', 0), 0, ' µm')} | "
                 f"中心 {fmt(nar_d['direct']['E_center_W_per_m2'], 4, ' W/m²')}，"
                 f"画幅均值 {fmt(nar_d['direct']['E_mean_W_per_m2'], 4, ' W/m²')}，"
                 f"总功率 {fmt_sci(nar_d['direct']['power_W'], 2, ' W')} | "
                 f"{fmt(nar_d['direct_over_image_power'], 2, '×')} |")
        L.append("")
        L.append(f"- **发光特性差异**：窄角度源的像面中心照度是全方向的 "
                 f"{fmt(de['image_E_peak_ratio_na_vs_lambert'], 2, '×')}，但成像总功率只有朗伯源的 "
                 f"1/{1.0 / de['image_power_ratio_na_vs_lambert']:.0f}——因为只有中央 "
                 f"±{fmt(de['narrow_emission']['domain_radius_mm'], 1, ' mm')} 的源区能进入镜头"
                 f"（其余光线全部射向镜头外），像从 Ø28.6 mm 的圆盘缩成一个 Ø~1.5 mm 的亮斑。")
        L.append("- **围挡的作用**：装上环形挡板（内孔=前组通光口径 8.85 mm）后，直射分量恒为 0；"
                 f"去掉挡板时，直射光功率是成像光的 "
                 f"{fmt(lam_d['direct_over_image_power'], 1)}×（朗伯）与 "
                 f"{fmt(nar_d['direct_over_image_power'], 1)}×（窄角度），像会被完全淹没。"
                 "窄角度源还有一个可验证的几何特征：**像面中心落在镜头自身的阴影里**"
                 "（半径 ≈8.9 mm 内没有直射光），只有周边被直射光覆盖。")
        L.append("")
        L.append("![发光特性对比](disc_emission/disc_emission_image.png)\n")
        L.append("![围挡作用](disc_emission/disc_emission_baffle.png)\n")
        L.append("![围挡示意](disc_emission/disc_emission_baffle_layout.png)\n")

    L.append("## 6. 校验\n")
    if vr.exists():
        L.append("完整逐项记录见 [`validation_report.md`](validation_report.md)。要点：\n")
        L.append("- 解析自检 7/7 通过（Snell/光程、单球面焦点、Airy 83.8%、朗伯总功率 0.15%、"
                 "窄发散角源 NA=0.01/0.05 定标、探测器分箱越界丢弃）")
        L.append("- 与 optiland 0.6.3 的近场对拍（`08_optiland_compare.py`）：同一批光线，"
                 "像面落点最大偏差 0.16 µm、rms 0.10 µm；同一口径下照度四位有效数字一致；"
                 "optiland 自身口径（不裁机械口径）偏高 11%")
        L.append("- 与 rayoptics 同一条物理光线在 7 个面上的交点偏差 2.7e-10 µm")
        L.append("- 与 optiland（无限远共轭）：EFL/F#/EPD 与主面/前焦距完全一致；瞳孔 0~0.95 的 6 条光线"
                 "像面 y 偏差 ≤ 0.074 µm；同一六角极坐标下点列图 RMS 4.36/4.37、12.22/12.22、"
                 "11.15/11.10 µm（0°/14°/20°，Δ≤0.05 µm）；20° 像高 |18.1349| vs |18.1350| mm")
        L.append("- 辐射度：轴上照度与 πL·sin²u′ 差 −2.6%（判据 ±3%）；小孔径极限（光阑 1/5）"
                 "r=15 mm 处 RI 85.9% vs cos⁴ 85.5%（偏差 +0.5%，判据 ±5%）")
        L.append("")
    L.append("## 7. 场景配置文件跑出的结果（scripts/07_run_scene.py）\n")
    scene_root = RES / "scenes"
    scene_csvs = sorted(scene_root.glob("*/summary.csv")) if scene_root.exists() else []
    if scene_csvs:
        L.append("下表由 `configs/*.yaml` 直接跑出（同一份场景文件可任意改发光面/镜头/遮挡屏/接收体）：\n")
        for csv_path in scene_csvs:
            name = csv_path.parent.name
            lines = [ln.rstrip("\n") for ln in csv_path.read_text(encoding="utf-8").splitlines() if ln.strip()]
            if not lines:
                continue
            L.append(f"**`{name}`**\n")
            header = lines[0].split(",")
            L.append("| " + " | ".join(header) + " |")
            L.append("|" + "---|" * len(header))
            for ln in lines[1:]:
                L.append("| " + " | ".join(ln.split(",")) + " |")
            L.append("")
    else:
        L.append("（未发现 results/scenes/*/summary.csv，可先运行 "
                 "`07_run_scene.py --config configs/...`）\n")

    L.append("## 8. 说明\n")
    L.append("- 所有照度均为几何光学的辐照度（W/m²），不含镀膜损耗、散射、偏振。")
    L.append("- 相对照度的归一化基准是 r<1.5 mm 的像元平均（避免单像元统计噪声）。")
    L.append("- 面光源辐亮度 L=1 W/(m²·sr)，强度 I=1 W/sr（点光源），可按比例线性缩放。")

    out = RES / "report.md"
    out.write_text("\n".join(L), encoding="utf-8")
    print(f"已写出 {out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())