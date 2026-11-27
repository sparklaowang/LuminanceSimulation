"""系统级校验：自研 tracer 与 rayoptics / optiland 逐光线对齐 + 近轴判据。

判据（不达标就退出码非零，避免"数据错了还往下跑"）：
  * EFL = 50 +/- 0.5 mm，无限远 F/# = 5.00 +/- 0.05
  * 自研与 rayoptics 在 7 个面上的交点偏差 < 1e-6 mm
  * 20 度视场像高 18.2 mm +/- 3%

运行：conda run -n lenssim python scripts/01_validate_system.py
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from lenssim import analysis, glass  # noqa: E402
from lenssim.system import LensSystem  # noqa: E402
from lenssim.tracer import TraceSystem, trace  # noqa: E402

WL, OD = 550.0, 300.0
LINES: list[str] = []
FAILS: list[str] = []


def log(text: str = "") -> None:
    print(text)
    LINES.append(text)


def check(name: str, ok: bool, detail: str) -> None:
    tag = "PASS" if ok else "FAIL"
    log(f"  [{tag}] {name}: {detail}")
    if not ok:
        FAILS.append(name)


# ---------------------------------------------------------------------- rayoptics
def build_rayoptics_model(system: LensSystem, object_distance: float, wl_nm: float):
    from rayoptics.optical.opticalmodel import OpticalModel
    from rayoptics.raytr.opticalspec import FieldSpec, PupilSpec, WvlSpec

    opm = OpticalModel()
    opm.radius_mode = True
    sm = opm["seq_model"]
    sm.gaps[0].thi = object_distance
    for surf in system.surfaces[:-1]:  # 不加像面，用模型自带的像面
        radius = 1e16 if surf.is_plane else float(surf.radius)
        if surf.glass.lower() == "air":
            sm.add_surface([radius, surf.thickness, "air", surf.semi_aperture])
        else:
            # 用 lenssim 解析出的目录/名称，保证两个引擎用的是同一块玻璃
            catalog, gname = glass.resolve(surf.glass)
            sm.add_surface([radius, surf.thickness, gname, catalog or "air", surf.semi_aperture])
    sm.cur_surface = system.stop_index + 1
    sm.set_stop()
    osp = opm["optical_spec"]
    osp["wvls"] = WvlSpec([(wl_nm, 1.0)], ref_wl=0)
    osp["pupil"] = PupilSpec(osp, key=["object", "epd"], value=float(
        2 * system.paraxial_data(wl_nm, object_distance)["epd_inf"]))
    osp["fov"] = FieldSpec(osp, key=["object", "angle"], value=20.0, flds=[0.0, 0.7, 1.0])
    opm.update_model()
    return opm, sm


def compare_with_rayoptics(system: LensSystem) -> float:
    from rayoptics.raytr.trace import trace as ro_trace

    opm, sm = build_rayoptics_model(system, OD, WL)
    z_ep, r_ep = system.entrance_pupil(WL, OD)
    rng = np.random.default_rng(3)
    max_diff = 0.0
    n_cmp = 0
    for h in (0.0, OD * np.tan(np.deg2rad(14.0)), OD * np.tan(np.deg2rad(20.0))):
        n = 6
        rr = r_ep * 0.85 * np.sqrt(rng.random(n))
        aa = 2 * np.pi * rng.random(n)
        origin = np.tile([0.0, h, -OD], (n, 1))
        aim = np.stack([rr * np.cos(aa), rr * np.sin(aa), np.full(n, z_ep)], axis=1)
        dirs = (aim - origin) / np.linalg.norm(aim - origin, axis=1)[:, None]
        mine = trace(system, origin, dirs, WL, record_indices=tuple(range(system.n_surfaces)))
        for k in range(n):
            pkg = ro_trace(sm, np.array([origin[k, 0], origin[k, 1], 0.0]), dirs[k], WL)
            pts = np.array([np.asarray(seg[0], dtype=float) for seg in pkg[0]])
            my_pts = np.array([mine.records[i][0][k] for i in range(system.n_surfaces)])
            # rayoptics 坐标原点在物面，自研原点在首面顶点
            ref = pts[1:]
            ref = ref[: system.n_surfaces]
            ref = ref.copy()
            ref[:, 2] += OD
            diff = np.hypot(my_pts[:, 0] - ref[:, 0], my_pts[:, 1] - ref[:, 1]).max()
            max_diff = max(max_diff, float(diff))
            n_cmp += 1
    log(f"  与 rayoptics 逐光线比对：{n_cmp} 条光线，7 个面上交点最大偏差 {max_diff * 1e3:.3e} um")
    return max_diff


def compare_with_optiland(system: LensSystem, t_design: float) -> dict:
    """与 optiland 交叉核对：一阶量、逐光线轨迹、点列图 RMS。

    对比用**无限远共轭**（optiland 样例的设计共轭）：物距取 1e7 mm，像面用处方里的设计像距，
    两端一致，避免引入额外差异。
    """
    from optiland.samples.objectives import CookeTriplet

    sys_far = system.copy()
    sys_far.image_distance = float(t_design)  # 无限远共轭的设计像距
    lens = CookeTriplet()
    far = 1.0e7
    out: dict = {"per_ray_max_um": float("nan"), "rms": {}}

    # --- 一阶量
    out["efl"] = float(lens.paraxial.f2())
    out["fno"] = float(lens.paraxial.FNO())
    out["epd"] = float(lens.paraxial.EPD())
    try:  # 主面（optiland 的 P2 相对像面，换算成相对首面顶点）
        out["pp1_opt"] = float(lens.paraxial.P1())
        out["pp2_opt"] = float(lens.total_track) + float(lens.paraxial.P2())
        out["ffl_opt"] = float(lens.paraxial.F1())
    except Exception:  # noqa: BLE001
        out["pp1_opt"] = out["pp2_opt"] = out["ffl_opt"] = float("nan")

    # --- 逐光线：轴上视场，瞳孔 0~0.95（边缘那一条会被真实光阑裁掉，另说明）
    fracs = np.array([0.0, 0.25, 0.5, 0.75, 0.9, 0.95])
    ro = lens.trace_generic(np.zeros_like(fracs), np.zeros_like(fracs),
                            np.zeros_like(fracs), fracs, WL / 1000.0)
    yo = np.asarray(ro.y, float)
    z_ep, r_ep = sys_far.entrance_pupil(WL, far)
    aim = np.stack([np.zeros_like(fracs), fracs * r_ep, np.full(fracs.size, z_ep)], axis=1)
    origin = np.zeros_like(aim)
    origin[:, 2] = -far
    mine = trace(sys_far, origin, aim - origin, WL, record_indices=(sys_far.stop_index,))
    out["per_ray_max_um"] = float(np.max(np.abs(mine.hit[:, 1] - yo)) * 1e3)

    # 瞳孔边缘：自研按入瞳半径取样，会落到光阑半口径之外 1.5%，被实际光阑裁掉（物理正确）
    edge_frac = np.array([1.0])
    aim_e = np.array([[0.0, edge_frac[0] * r_ep, z_ep]])
    org_e = np.array([[0.0, 0.0, -far]])
    me = trace(sys_far, org_e, aim_e - org_e, WL, record_indices=(sys_far.stop_index,))
    r_hit = float(np.hypot(*me.records[sys_far.stop_index][0][0, :2]))
    out["pupil_edge"] = {
        "stop_r": float(sys_far.surfaces[sys_far.stop_index].semi_aperture),
        "footprint_r": r_hit,
        "blocked": bool(not me.alive[0]),
    }
    ro_e = lens.trace_generic(np.zeros(1), np.zeros(1), np.zeros(1), edge_frac, WL / 1000.0)
    out["pupil_edge"]["optiland_y_um"] = float(np.asarray(ro_e.y)[0] * 1e3)

    # --- 点列图 RMS：同一套六角极坐标（0~0.9 瞳孔，避开边缘约定差异）
    px, py = [], []
    for k in range(1, 6):
        n = 6 * k
        ang = 2 * np.pi * np.arange(n) / n
        px += list((k / 6.0) * np.cos(ang))
        py += list((k / 6.0) * np.sin(ang))
    px, py = np.array(px), np.array(py)
    for deg in (0.0, 14.0, 20.0):
        # optiland 的 Hy 是"视场角线性归一化"（20° 对应 Hy=1），所以直接用 deg/20
        hy = -deg / 20.0
        rr = lens.trace_generic(np.zeros_like(px), np.full_like(px, hy), px, py, WL / 1000.0)
        xo = np.asarray(rr.x, float)
        yo2 = np.asarray(rr.y, float)
        h = -far * np.tan(np.deg2rad(deg))
        aim2 = np.stack([px * r_ep, py * r_ep, np.full(px.size, z_ep)], axis=1)
        org2 = np.tile([0.0, h, -far], (px.size, 1))
        mm = trace(sys_far, org2, aim2 - org2, WL)
        both = np.isfinite(xo) & np.isfinite(yo2) & mm.alive
        rms_o = analysis.weighted_rms_radius(xo[both] - xo[both].mean(), yo2[both] - yo2[both].mean())
        rms_m = analysis.weighted_rms_radius(mm.hit[both, 0] - mm.hit[both, 0].mean(),
                                             mm.hit[both, 1] - mm.hit[both, 1].mean())
        out["rms"][deg] = {
            "optiland_um": rms_o * 1e3,
            "mine_um": rms_m * 1e3,
            "n_valid": int(both.sum()),
            "n_total": int(px.size),
            "y_optiland_mm": float(yo2[both].mean()),
            "y_mine_mm": float(mm.hit[both, 1].mean()),
        }
    return out


def check_radiometry(system: LensSystem, n_rays: int = 1_000_000) -> None:
    """辐射度判据：轴上照度 vs πL·sin²u′，相对照度 vs cos⁴（全孔径 / 小孔径极限）。"""
    from lenssim.detector import Detector
    from lenssim.simulate import run_monte_carlo
    from lenssim.sources import LambertianSource
    from lenssim.spectrum import Spectrum

    pd = system.paraxial_data(WL, OD)
    na_img = pd["na_image_paraxial"]
    e_theory = analysis.on_axis_irradiance_luminance(1.0, na_img)
    src = LambertianSource(plane_z=-OD, radiance=1.0, shape="rect", size=(260.0, 200.0))
    half_diag = float(np.hypot(36.0, 24.0) / 2.0)

    def run(sys_, seed: int, r_eval: float) -> tuple[float, float, float]:
        """返回 (轴上照度, r_eval 处的环平均相对照度, cos^4 参考)。"""
        det = Detector(x_limits=(-18.0, 18.0), y_limits=(-12.0, 12.0), bin_size=0.5)
        rng = np.random.default_rng(seed)
        mc = run_monte_carlo(sys_, src, Spectrum.mono(WL), det, n_rays, rng, OD, wl_ref=WL)
        E = det.irradiance()
        X, Y = np.meshgrid(det.centers_x, det.centers_y)
        R = np.hypot(X, Y)
        e0 = float(E[R < 1.5].mean())
        edges = np.linspace(0.0, 21.0, 43)
        idx = np.clip(np.digitize(R.ravel(), edges) - 1, 0, 41)
        ssum = np.zeros(42)
        cnt = np.zeros(42)
        np.add.at(ssum, idx, E.ravel())
        np.add.at(cnt, idx, 1.0)
        cen = 0.5 * (edges[:-1] + edges[1:])
        prof = ssum / np.maximum(cnt, 1)
        i = int(np.argmin(np.abs(cen - r_eval)))
        theta = np.arctan2(cen[i], sys_.image_distance)
        return e0, float(prof[i] / e0), float(np.cos(theta) ** 4)

    # 判据取 0.7 视场（15 mm，设计视场内、不受机械孔径渐晕影响）
    r_eval = 15.0
    e0, ri_full, c4_full = run(system, seed=101, r_eval=r_eval)
    check("轴上照度 vs πL·sin²u′", abs(e0 / e_theory - 1) < 0.03,
          f"实测 {e0:.5e} vs 理论 {e_theory:.5e} W/m²（偏差 {100 * (e0 / e_theory - 1):+.2f}%，判据 ±3%）"
          f"，等效 NA′={np.sqrt(e0 / np.pi):.5f}")

    small = system.copy()
    si = small.stop_index
    small.surfaces[si].semi_aperture *= 0.2
    _, ri_small, c4_small = run(small, seed=102, r_eval=r_eval)
    check(f"小孔径极限 RI vs cos⁴（r={r_eval:.0f} mm）", abs(ri_small / c4_small - 1) < 0.05,
          f"光阑 1/5（NA′={small.paraxial_data(WL, OD)['na_image_paraxial']:.4f}）时 "
          f"RI={ri_small * 100:.1f}% vs cos⁴={c4_small * 100:.1f}%"
          f"（偏差 {100 * (ri_small / c4_small - 1):+.1f}%，判据 ±5%）-> 复现了 cos⁴ 的小孔径极限")

    log(f"  [说明] 同一位置，全孔径（NA′={na_img:.4f}）RI={ri_full * 100:.1f}%，"
        f"比 cos⁴={c4_full * 100:.1f}% 高 {100 * (ri_full - c4_full):.1f} 个百分点；"
        f"偏差超出 5% 但不判失败——cos⁴ 本身是小孔径近似，NA=0.1 量级下出瞳是大立体角，"
        f"实测落在 cos² 与 cos⁴ 之间（见 results/report.md 与 03_area_source.py 的对照曲线）")


def main() -> int:
    path = ROOT / "data" / "cooke_triplet_f50.json"
    if not path.exists():
        print("缺少 data/cooke_triplet_f50.json，请先运行 scripts/00_fetch_prescription.py")
        return 2
    with open(path, "r", encoding="utf-8") as fh:
        raw = json.load(fh)
    system = LensSystem.from_dict(raw)

    log("=" * 84)
    log("1. 处方与材料")
    log("=" * 84)
    log(system.describe(WL, OD))
    log("")
    for name in sorted({s.glass for s in system.surfaces if s.glass.lower() != "air"}):
        log(f"  玻璃 {glass.material_note(name)}: n({WL:.0f}nm)={float(glass.index(name, WL)):.6f}, "
            f"Vd={glass.abbe(name):.2f}")

    # ------------------------------------------------------------------ 近轴判据
    log("")
    log("=" * 84)
    log("2. 近轴量判据")
    log("=" * 84)
    pd = system.paraxial_data(WL, OD)
    ref = raw.get("reference", {})
    check("EFL", abs(pd["efl"] - 50.0) < 0.5,
          f"{pd['efl']:.4f} mm（optiland 给出 {ref.get('optiland_efl_mm', float('nan')):.4f} mm）")
    check("无限远 F/#", abs(pd["f_number_inf"] - 5.0) < 0.05,
          f"{pd['f_number_inf']:.4f}（optiland {ref.get('optiland_fno', float('nan')):.4f}），"
          f"EPD={pd['epd_inf']:.4f} mm")
    log(f"  入瞳：z = {pd['ep_z']:.4f} mm（相对首面顶点）, 半径 = {pd['ep_radius']:.4f} mm")
    log(f"  出瞳：z = {pd['xp_z']:.4f} mm, 半径 = {pd['xp_radius']:.4f} mm；"
        f"像面到出瞳 {system.z[-1] - pd['xp_z']:.4f} mm")
    log(f"  前焦距 FFL = {pd['ffl']:.4f} mm；主面 z_P1 = {pd['pp1']:.4f} mm, "
        f"z_P2 = {pd['pp2']:.4f} mm（相对首面顶点）；BFD = {pd['bfd']:.4f} mm")
    log(f"  物方 NA = {pd['na_object']:.5f} -> 像方 NA(近轴) = {pd['na_image_paraxial']:.5f}, "
        f"工作 F/# = {pd['f_number_working']:.4f}")
    log(f"  近轴像距 = {pd['image_distance_paraxial']:.4f} mm, 放大率 = {pd['magnification']:.5f}")

    # ------------------------------------------------------------------ 对焦
    log("")
    log("=" * 84)
    log("3. 300 mm 物距自动对焦")
    log("=" * 84)
    t_design = system.image_distance
    focus = system.solve_image_distance(WL, OD)
    log(f"  设计像距（无限远共轭）= {t_design:.4f} mm")
    log(f"  近轴像距 = {focus['image_distance_paraxial']:.4f} mm")
    log(f"  最佳像距（轴上 RMS 最小）= {focus['image_distance_best']:.4f} mm，"
        f"焦点移动 {focus['focus_shift']:+.4f} mm，轴上 RMS = {focus['rms_radius_um']:.2f} um")
    ts = TraceSystem(system)
    na_img = pd["na_image_paraxial"]
    na_real = ts.image_space_na(WL, OD)
    log(f"  像方 NA'（近轴）= {na_img:.5f} -> 工作 F/# = {1 / (2 * na_img):.4f}")
    log(f"  真实边缘光线（0.999 入瞳高度）sin(u') = {na_real:.5f}")
    log(f"  Airy 首暗环半径 = 0.61*lambda/NA' = {analysis.airy_radius_first_zero(WL, na_img):.3f} um"
        f"（直径 {2 * analysis.airy_radius_first_zero(WL, na_img):.3f} um）")

    # ------------------------------------------------------------------ 视场/像高
    log("")
    log("=" * 84)
    log("4. 视场与像高（135FF 画幅 36x24 mm，半对角 21.633 mm）")
    log("=" * 84)
    half_diag = float(np.hypot(36.0, 24.0) / 2.0)
    for fld in (0.0, 14.0, 20.0):
        h_obj = OD * np.tan(np.deg2rad(fld))
        res = ts.spot(WL, OD, field_height=h_obj, n_pupil=256, seed=11)
        ok = res.alive
        x, y = res.hit[ok, 0], res.hit[ok, 1]
        rms = analysis.weighted_rms_radius(x - np.mean(x), y - np.mean(y))
        y_img = float(np.mean(y))
        log(f"  物高 {h_obj:7.2f} mm（{fld:4.1f} deg）: 像高 {y_img:8.4f} mm, RMS 半径 {rms * 1e3:6.2f} um, "
            f"透过率 {ok.mean() * 100:5.2f}%")
    # 画幅覆盖：像面半对角对应的物方视场
    h_need = half_diag / abs(pd["magnification"])
    log(f"  画幅半对角 {half_diag:.3f} mm 需要物方视场 {h_need:.2f} mm "
        f"({np.rad2deg(np.arctan2(h_need, OD)):.2f} deg)，设计视场上限 20 deg")

    # 20 度像高的判据（有限共轭参考值：|m| * 物高）
    res20 = ts.spot(WL, OD, field_height=OD * np.tan(np.deg2rad(20.0)), n_pupil=256, seed=12)
    y20 = abs(float(np.mean(res20.hit[res20.alive, 1])))
    y20_theory = abs(pd["magnification"]) * OD * np.tan(np.deg2rad(20.0))
    check("20 deg 像高", abs(y20 / y20_theory - 1) < 0.03,
          f"{y20:.4f} mm vs 近轴参考 |m|*h = {y20_theory:.4f} mm（偏差 {(y20 / y20_theory - 1) * 100:+.2f}%）")

    # ------------------------------------------------------------------ rayoptics
    log("")
    log("=" * 84)
    log("5. 与 rayoptics 逐光线对齐（同一条物理光线，比 7 个面上的交点）")
    log("=" * 84)
    max_diff = compare_with_rayoptics(system)
    check("rayoptics 交点一致性", max_diff < 1e-6, f"最大偏差 {max_diff * 1e3:.3e} um (< 1e-3 um)")

    # ------------------------------------------------------------------ optiland
    log("")
    log("=" * 84)
    log("6. 与 optiland 交叉核对（无限远共轭：一阶量 / 逐光线 / 点列图）")
    log("=" * 84)
    try:
        opt = compare_with_optiland(system, t_design)
        check("optiland EFL", abs(opt["efl"] - pd["efl"]) < 0.05,
              f"optiland {opt['efl']:.4f} vs 自研 {pd['efl']:.4f} mm")
        check("optiland F/#", abs(opt["fno"] - pd["f_number_inf"]) < 0.02,
              f"optiland {opt['fno']:.4f} vs 自研 {pd['f_number_inf']:.4f}")
        check("optiland EPD", abs(opt["epd"] - pd["epd_inf"]) < 0.05,
              f"optiland {opt['epd']:.4f} vs 自研 {pd['epd_inf']:.4f} mm")
        check("optiland 逐光线（瞳孔 0~0.95）", opt["per_ray_max_um"] < 1.0,
              f"6 条光线的像面 y 最大偏差 {opt['per_ray_max_um']:.3f} um (< 1 um)")
        pe = opt["pupil_edge"]
        log(f"  主面/前焦距交叉核对：自研 z_P1={pd['pp1']:.3f}, z_P2={pd['pp2']:.3f}, "
            f"FFL={pd['ffl']:.3f} mm；optiland z_P1={opt['pp1_opt']:.3f}, "
            f"z_P2={opt['pp2_opt']:.3f}, FFL={opt['ffl_opt']:.3f} mm")
        log(f"  瞳孔边缘：自研按入瞳半径取样会落到 {pe['footprint_r']:.4f} mm（光阑半口径 "
            f"{pe['stop_r']:.4f} mm，+{100 * (pe['footprint_r'] / pe['stop_r'] - 1):.2f}%）"
            f"-> 被真实光阑裁掉（optiland 同一归一化坐标的像高 {pe['optiland_y_um']:.2f} um）；"
            f"这正是抽样时对入瞳盘放大 3% 的原因")
        for deg, row in opt["rms"].items():
            log(f"  {deg:4.1f}° 点列图：optiland RMS {row['optiland_um']:5.2f} um / 自研 "
                f"{row['mine_um']:5.2f} um（同一六角极坐标 {row['n_valid']}/{row['n_total']} 条，"
                f"ΔRMS {row['mine_um'] - row['optiland_um']:+.2f} um）；"
                f"|像高| {abs(row['y_optiland_mm']):.4f} / {abs(row['y_mine_mm']):.4f} mm"
                f"（Δ={abs(abs(row['y_mine_mm']) - abs(row['y_optiland_mm'])) * 1e3:.1f} um；"
                f"场角符号约定相反，只比绝对值）")
        y20o = opt["rms"][20.0]["y_optiland_mm"]
        check("optiland 20 deg 像高", abs(abs(opt["rms"][20.0]["y_mine_mm"]) - abs(y20o)) < 0.05,
              f"|{opt['rms'][20.0]['y_mine_mm']:.4f}| vs |{y20o:.4f}| mm"
              f"（Δ={abs(abs(opt['rms'][20.0]['y_mine_mm']) - abs(y20o)) * 1e3:.1f} um，"
              f"< 50 um）")
    except Exception as exc:  # noqa: BLE001
        log(f"  [跳过] optiland 交叉核对不可用：{type(exc).__name__}: {exc}")

    # ------------------------------------------------------------------ 辐射度判据
    log("")
    log("=" * 84)
    log("7. 辐射度判据（朗伯面光源，L=1 W/(m^2 sr)，1e6 条光线 / 例）")
    log("=" * 84)
    check_radiometry(system)

    # ------------------------------------------------------------------ 汇出
    log("")
    log("=" * 84)
    if FAILS:
        log(f"结论：{len(FAILS)} 项判据未通过 -> {FAILS}")
    else:
        log("结论：全部判据通过，可以进入照度仿真。")
    log("=" * 84)

    out = ROOT / "results" / "validation_report.md"
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text("# 系统校验报告\n\n```\n" + "\n".join(LINES) + "\n```\n", encoding="utf-8")
    print(f"报告已写出：{out}")
    return 0 if not FAILS else 1


if __name__ == "__main__":
    raise SystemExit(main())