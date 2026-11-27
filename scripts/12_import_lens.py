"""从 Zemax ``.zmx`` / CODE V ``.seq`` 导入镜头模型，并做往返 + 端到端自检。

用法：
    # 1) 导入并打印面表/近轴量（和本仓库 JSON 对得上时会给出偏差）
    python scripts/12_import_lens.py data/import/cooke_triplet.zmx
    python scripts/12_import_lens.py data/import/cooke_triplet.seq --compare data/cooke_triplet_f50.json

    # 2) 转成本仓库 JSON（之后就能直接在 configs/*.yaml 里用）
    python scripts/12_import_lens.py my_lens.zmx --out data/lenses/my_lens.json

    # 3) 玻璃名对不上时显式映射；遇到非球面/倾斜强制近似
    python scripts/12_import_lens.py x.zmx --glass-map "SK16_OHARA=N-SK16" --approximate

    # 4) 自检：往返一致性 / 单位换算 / 光阑规则 / 不支持面型 / 场景接入
    python scripts/12_import_lens.py --selftest

产物：``--out`` 指定的 JSON；自检另写 ``results/import_selftest.md``。
"""

from __future__ import annotations

import argparse
import json
import tempfile
import traceback
from pathlib import Path

from _common import RESULTS, ROOT, out_path

from lenssim import LensSystem
from lenssim.fileio import (UnsupportedFeatureError, codev, read_lens, write_lens,
                            zemax)

DATA = ROOT / "data" / "cooke_triplet_f50.json"
OD = 300.0
WL = 550.0


# ---------------------------------------------------------------------- 展示
def describe(system: LensSystem, object_distance: float = OD) -> str:
    pd = system.paraxial_data(WL, object_distance)
    imp = system.meta.get("import", {})
    lines = [
        f"系统  : {system.name}",
        f"来源  : {system.source}  （格式 {imp.get('format', 'json')}，"
        f"单位 {imp.get('units', 'mm')}×{imp.get('unit_scale_to_mm', 1.0):g}）",
        f"面数  : {system.n_surfaces - 1} 个镜面 + 像面，光阑在第 {system.stop_index} 面"
        f"（{imp.get('stop_rule', '—')}）",
        "",
        f"{'#':>2} {'R(mm)':>14} {'t(mm)':>11} {'玻璃':>8} {'半口径':>10}  备注",
        "-" * 74,
    ]
    for i, s in enumerate(system.surfaces):
        r = "           inf" if s.is_plane else f"{s.radius:14.5f}"
        flags = []
        if s.is_stop:
            flags.append("STOP")
        if s.is_image:
            flags.append("IMA")
        lines.append(f"{i:>2} {r} {s.thickness:11.5f} {s.glass:>8} "
                     f"{s.semi_aperture:10.4f}  {s.comment} {' '.join(flags)}".rstrip())
    lines += [
        "",
        f"近轴量（λ={WL:.1f} nm, 物距={object_distance:.1f} mm）:",
        f"  EFL={pd['efl']:.6f} mm   F/#(∞)={pd['f_number_inf']:.6f}   "
        f"EPD={pd['epd_inf']:.6f} mm",
        f"  近轴像距={pd['image_distance_paraxial']:.6f} mm   m={pd['magnification']:.6f}",
    ]
    for w in imp.get("warnings", []):
        lines.append(f"  [提示] {w}")
    for a in imp.get("approximations", []):
        lines.append(f"  [近似] {a}")
    return "\n".join(lines)


def compare(a: LensSystem, b: LensSystem, tol_mm: float = 1e-6) -> dict:
    """逐面对比两个系统（R / 厚度 / 口径 / 玻璃 / STOP）。"""
    res = {"surfaces": min(a.n_surfaces, b.n_surfaces), "max_dev_mm": 0.0,
           "glass_mismatch": [], "stop_same": a.stop_index == b.stop_index,
           "ok": True}
    for i in range(min(a.n_surfaces, b.n_surfaces)):
        sa, sb = a.surfaces[i], b.surfaces[i]
        for k in ("thickness", "semi_aperture"):
            res["max_dev_mm"] = max(res["max_dev_mm"], abs(getattr(sa, k) - getattr(sb, k)))
        if (sa.radius is None) != (sb.radius is None):
            res["max_dev_mm"] = float("inf")
        elif sa.radius is not None:
            res["max_dev_mm"] = max(res["max_dev_mm"], abs(sa.radius - sb.radius))
        if sa.glass != sb.glass:
            res["glass_mismatch"].append((i, sa.glass, sb.glass))
    pd_a = a.paraxial_data(WL, OD)
    pd_b = b.paraxial_data(WL, OD)
    res["efl_a"], res["efl_b"] = pd_a["efl"], pd_b["efl"]
    res["efl_rel"] = abs(pd_a["efl"] / pd_b["efl"] - 1.0)
    res["ok"] = (a.n_surfaces == b.n_surfaces and res["max_dev_mm"] <= tol_mm
                 and not res["glass_mismatch"] and res["stop_same"]
                 and res["efl_rel"] <= 1e-6)
    return res


# ---------------------------------------------------------------------- 导入
def import_one(path: Path, args) -> dict:
    glass_map = {}
    for item in args.glass_map or []:
        src, _, dst = item.partition("=")
        glass_map[src.strip()] = dst.strip()
    system = read_lens(path, strict=not args.approximate, glass_map=glass_map or None,
                       scale=args.scale)
    print(describe(system))

    report = {"file": str(path), "format": system.meta.get("import", {}).get("format"),
              "surfaces": system.n_surfaces - 1,
              "efl_mm": system.paraxial_data(WL, OD)["efl"],
              "import": system.meta.get("import", {})}

    if args.compare:
        ref = LensSystem.from_file(args.compare)
        cmp = compare(ref, system)
        report["compare"] = cmp
        print(f"\n与 {Path(args.compare).name} 对比：面 {cmp['surfaces']}，"
              f"max|Δ|={cmp['max_dev_mm']:.3e} mm，ΔEFL={cmp['efl_rel']*100:.2e}%，"
              f"光阑{'一致' if cmp['stop_same'] else '不一致'} -> "
              f"{'PASS' if cmp['ok'] else 'FAIL'}")
        if cmp["glass_mismatch"]:
            print(f"  玻璃差异: {cmp['glass_mismatch']}")

    if args.out:
        out = Path(args.out)
        out.parent.mkdir(parents=True, exist_ok=True)
        system.save(out)
        print(f"\n已写出: {out}")
        report["out"] = str(out)
    return report


# ---------------------------------------------------------------------- 自检
class _Case:
    def __init__(self, name: str):
        self.name = name
        self.ok = True
        self.notes: list[str] = []

    def check(self, cond: bool, msg: str) -> None:
        self.notes.append(("PASS " if cond else "FAIL ") + msg)
        self.ok = self.ok and bool(cond)

    def close(self, exc: Exception | None = None) -> "_Case":
        if exc is not None:
            self.ok = False
            self.notes.append(f"FAIL 抛出异常: {type(exc).__name__}: {exc}")
        print(f"[{'PASS' if self.ok else 'FAIL'}] {self.name}")
        for n in self.notes:
            print(f"       {n}")
        return self


def _selftest_roundtrip(fmt: str) -> _Case:
    c = _Case(f"往返：JSON -> {fmt} -> LensSystem")
    ref = LensSystem.from_file(DATA)
    out = out_path(f"import_selftest/cooke_roundtrip.{fmt}")
    write_lens(ref, out, wavelengths_nm=[480.0, 550.0, 650.0])
    got = read_lens(out)
    cmp = compare(ref, got)
    c.check(cmp["max_dev_mm"] <= 1e-8, f"逐面 max|Δ| = {cmp['max_dev_mm']:.2e} mm (≤1e-8)")
    c.check(cmp["efl_rel"] <= 1e-9, f"ΔEFL = {cmp['efl_rel']*100:.2e}% (≤1e-9)")
    c.check(cmp["stop_same"], f"光阑面 = {got.stop_index}")
    c.check(abs(got.meta["object_distance_mm"] - OD) < 1e-9,
            f"物距 = {got.meta['object_distance_mm']:.6f} mm")
    return c


def _selftest_zemax_quirks() -> _Case:
    c = _Case("Zemax 写法兼容：注释行 / 目录前缀玻璃 / STOP 写在 SURF 行 / 只有 ENPD")
    text = """VERS 230100 27 30 8E6 0 0
MODE SEQ
NAME quirk check
UNIT MM X W X CM MR CPMM
! 这一行是注释，应被忽略
WAVM 1 0.550000 1.000000
WAVM 2 0.480000 1.000000
ENPD 10.0
SURF 0
  TYPE STANDARD
  CURV 0
  DISZ 3.000000000E+02
SURF 1
  TYPE STANDARD
  CURV 4.5426484276E-02
  DISZ 3.25896
  GLAS SCHOTT SK16 0 0 1.620410 60.323698
  DIAM 8.85
SURF 2
  TYPE STANDARD
  CURV 0
  DISZ 100
  STOP
SURF 3
  TYPE STANDARD
  CURV 0
  DISZ 0
ENDP
"""
    s = zemax.parse_zmx(text, source="inline.zmx")
    c.check(s.n_surfaces == 3, f"面数 = {s.n_surfaces - 1} 个镜面 + 像面")
    c.check(s.surfaces[0].glass == "SK16", f"'SCHOTT SK16' -> '{s.surfaces[0].glass}'")
    c.check(s.meta["import"]["glass_renames"].get("SCHOTT SK16") == "SK16", "记录玻璃名归一")
    c.check(s.stop_index == 1, f"STOP 写在 SURF 4 之前的第 {s.stop_index} 面")
    pd = s.paraxial_data(WL, OD)
    c.check(abs(pd["epd_inf"] - 10.0) < 1e-6, f"仅凭 ENPD 反解出 EPD = {pd['epd_inf']:.6f} mm")
    c.check(abs(s.meta["object_distance_mm"] - OD) < 1e-9, "SURF 0 的 DISZ 当成物距")
    return c


def _selftest_codev_ranges() -> _Case:
    c = _Case("CODE V 写法兼容：显式面号区间 / 自动补像面")
    text = """LEN NEW
DIM MM
WL 0.55
REF 1
TITLE 'range check'
SO 0 0
  THI 300
S 1
  RDY S1..S2 40 -40
  THI S1..S2 4 50
  SDY S1..S2 8 8
  GLA SK16
  STO
END
"""
    s = codev.parse_seq(text, source="inline.seq")
    c.check(s.n_surfaces == 3, f"面数 = {s.n_surfaces}（补了像面）")
    c.check(abs(s.surfaces[0].radius - 40.0) < 1e-9 and abs(s.surfaces[1].radius + 40.0) < 1e-9,
            "RDY 区间赋值 40 / -40")
    c.check(abs(s.image_distance - 50.0) < 1e-9, f"像距 = {s.image_distance:.6f} mm")
    c.check(s.stop_index == 0, f"STO 落在第 {s.stop_index} 面")
    c.check(30.0 < s.efl(WL) < 35.0, f"EFL = {s.efl(WL):.4f} mm（biconvex 40/40, n≈1.62）")
    return c


def _selftest_units() -> _Case:
    c = _Case("单位换算：UNIT INCH / DIM IN")
    zmx = """VERS 1
MODE SEQ
UNIT INCH
SURF 0
  CURV 0
  DISZ 12
SURF 1
  CURV 0.1
  DISZ 0.2
  DIAM 0.5
  STOP
SURF 2
  CURV 0
  DISZ 0
ENDP
"""
    s = zemax.parse_zmx(zmx, source="inch.zmx")
    c.check(abs(s.meta["object_distance_mm"] - 304.8) < 1e-9,
            f"12 in -> {s.meta['object_distance_mm']:.4f} mm")
    c.check(abs(s.surfaces[0].radius - 10 * 25.4) < 1e-9,
            f"R=1/0.1 in -> {s.surfaces[0].radius:.4f} mm")
    seq = """LEN NEW
DIM IN
WL 0.55
SO 0 0
  THI 12
S 1
  RDY 0.5
  THI 0.1
  SDY 0.2
  STO
END
"""
    t = codev.parse_seq(seq, source="inch.seq")
    c.check(abs(t.surfaces[0].radius - 12.7) < 1e-9, f"R=0.5 in -> {t.surfaces[0].radius:.4f} mm")
    c.check(abs(t.image_distance - 2.54) < 1e-9, f"像距 -> {t.image_distance:.4f} mm")
    return c


def _selftest_unsupported() -> _Case:
    c = _Case("不支持的面型：非球面/倾斜报错，strict=False 时降级并记录")
    asphere = """VERS 1
MODE SEQ
UNIT MM
SURF 0
  CURV 0
  DISZ 10
SURF 1
  TYPE EVENASPH
  CURV 0.05
  DISZ 2
  CONI -0.5
  DIAM 5
  STOP
SURF 2
  CURV 0
  DISZ 0
ENDP
"""
    try:
        zemax.parse_zmx(asphere, source="asphere.zmx")
    except UnsupportedFeatureError as exc:
        c.check(True, f"非球面被拒绝: {str(exc)[:44]}…")
    else:
        c.check(False, "非球面居然被接受了")

    s = zemax.parse_zmx(asphere, strict=False, source="asphere.zmx")
    c.check(s.surfaces[0].is_stop and abs(s.surfaces[0].radius - 20.0) < 1e-9,
            "strict=False 时保留球面曲率并继续")
    c.check(len(s.meta["import"]["approximations"]) >= 2,
            f"记录 {len(s.meta['import']['approximations'])} 条近似")

    tilt = """MODE SEQ
UNIT MM
SURF 0
  DISZ 10
SURF 1
  TYPE COORDBRK
  DISZ 1
SURF 2
  CURV 0
  DISZ 0
ENDP
"""
    try:
        zemax.parse_zmx(tilt, source="tilt.zmx")
    except UnsupportedFeatureError:
        c.check(True, "坐标断点（倾斜）被拒绝")
    else:
        c.check(False, "坐标断点居然被接受了")

    missing = Path(tempfile.gettempdir()) / "lenssim__missing__.len"
    if missing.exists():
        missing.unlink()
    try:
        codev.read_seq(missing)
    except FileNotFoundError:
        c.check(True, "缺失文件时抛 FileNotFoundError（不当成模型解析失败）")
    except Exception as exc:
        c.check(False, f"缺失文件时的异常类型不符合预期: {type(exc).__name__}")
    b = Path(tempfile.gettempdir()) / "lenssim_binary.len"
    b.write_bytes(b"\x00\x01\x02CODEV\x00\x00binary" * 40)
    try:
        codev.read_seq(b)
    except UnsupportedFeatureError as exc:
        c.check("二进制" in str(exc) or ".seq" in str(exc), f"二进制 .len 给出明确提示: {str(exc)[:40]}…")
    else:
        c.check(False, "二进制 .len 没有被识别")
    return c


def _selftest_scene() -> _Case:
    c = _Case("场景接入：configs 风格 YAML 里直接写 .zmx")
    yml = out_path("import_selftest/scene_zmx.yaml")
    zmx = (ROOT / "data" / "import" / "cooke_triplet.zmx").as_posix()
    yml.write_text(
        "name: import_selftest\n"
        "lens:\n"
        f"  prescription: '{zmx}'\n"
        "  focus: {mode: paraxial, object_distance: 300}\n"
        "spectrum: mono:550\n"
        "sources:\n"
        "  - {name: p, type: point, intensity: 1.0}\n"
        "receivers:\n"
        "  - {name: r, half_width: 0.5, bin: 0.05}\n"
        "runs: ['p -> r']\n"
        "simulation: {rays: 1e4, seed: 3}\n",
        encoding="utf-8",
    )
    from lenssim.scene import load_scene

    scene = load_scene(yml)
    c.check(abs(scene.system.efl(WL) / 50.0 - 1.0) < 1e-5,
            f"场景里 EFL = {scene.system.efl(WL):.6f} mm")
    c.check(abs(scene.system.image_distance - 51.933277) < 1e-3,
            f"近轴像距 = {scene.system.image_distance:.6f} mm")
    c.check(scene.system.meta["import"]["format"] == "zemax-zmx",
            "场景保留了导入体检信息")
    return c


def selftest() -> int:
    cases = [
        _selftest_roundtrip("zmx"),
        _selftest_roundtrip("seq"),
        _selftest_zemax_quirks(),
        _selftest_codev_ranges(),
        _selftest_units(),
        _selftest_unsupported(),
    ]
    try:
        cases.append(_selftest_scene())
    except Exception as exc:   # PyYAML 缺失等
        c = _Case("场景接入：configs 风格 YAML 里直接写 .zmx")
        c.check(False, f"跳过/失败: {type(exc).__name__}: {exc}")
        cases.append(c.close())

    md = ["# 外部模型导入自检（`scripts/12_import_lens.py --selftest`）", "",
          "| 用例 | 结果 | 细节 |", "|---|---|---|"]
    for c in cases:
        md.append(f"| {c.name} | {'PASS' if c.ok else 'FAIL'} | "
                  + "<br>".join(n.replace("|", "\\|") for n in c.notes) + " |")
    ok = all(c.ok for c in cases)
    md += ["", f"**总结果：{'全部通过' if ok else '存在失败'}**", ""]
    (RESULTS / "import_selftest.md").write_text("\n".join(md), encoding="utf-8")
    print(f"\n结果已写入 results/import_selftest.md（{sum(c.ok for c in cases)}/{len(cases)} 通过）")
    return 0 if ok else 1


# ---------------------------------------------------------------------- main
def main() -> int:
    ap = argparse.ArgumentParser(description="导入 Zemax .zmx / CODE V .seq 模型")
    ap.add_argument("model", nargs="?", help="要导入的 .zmx / .seq / .len / .json")
    ap.add_argument("--out", default=None, help="转换后的 JSON 输出路径")
    ap.add_argument("--compare", default=None, help="参考处方（JSON），用于逐面/近轴对比")
    ap.add_argument("--glass-map", action="append", default=None,
                    metavar="SRC=DST", help="玻璃名映射，可重复：--glass-map 'XYZ=N-SK16'")
    ap.add_argument("--approximate", action="store_true",
                    help="遇到非球面/倾斜/偏心时近似为球面（默认直接报错）")
    ap.add_argument("--scale", type=float, default=1.0, help="整体缩放（在文件单位之外再乘）")
    ap.add_argument("--selftest", action="store_true", help="跑往返/兼容性/场景接入自检")
    args = ap.parse_args()

    if args.selftest:
        return selftest()
    if not args.model:
        ap.error("请给出要导入的模型文件，或加 --selftest")

    try:
        report = import_one(Path(args.model), args)
    except (UnsupportedFeatureError, ValueError) as exc:
        print(f"\n导入失败：{type(exc).__name__}: {exc}")
        return 2
    except Exception:
        traceback.print_exc()
        return 1

    if args.out:
        stem = Path(args.out).with_suffix("")
        (stem.parent / f"{stem.name}.import.json").write_text(
            json.dumps(report, ensure_ascii=False, indent=2, default=float), encoding="utf-8")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())