"""导入/导出的公用工具：单位换算、数值解析、玻璃名归一、面表收尾。

约定与 ``lenssim.system`` 一致：长度 mm、波长 nm、首个面顶点在 z = 0，
每个面的 ``thickness`` 是"到下一个面的轴向距离"，最后一个面是像面。
"""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np

from .. import glass
from ..system import LensSystem, Surface

# 与 Surface / scene.py 的约定一致：口径大到等于不遮挡
NO_VIGNETTE = 1.0e4
# 超过这个"半径"就当成平面（CODE V 常用 1e10 表示平面）
PLANE_RADIUS = 1.0e8

_UNIT_TO_MM = {
    "MM": 1.0, "MILLIMETER": 1.0, "MILLIMETERS": 1.0, "MILLIMETRE": 1.0,
    "CM": 10.0, "CENTIMETER": 10.0, "CENTIMETERS": 10.0,
    "M": 1000.0, "METER": 1000.0, "METERS": 1000.0, "METRE": 1000.0,
    "IN": 25.4, "INCH": 25.4, "INCHES": 25.4,
    "UM": 1.0e-3, "MICRON": 1.0e-3, "MICRONS": 1.0e-3,
}

_AIR_NAMES = {"", "AIR", "VAC", "VACUUM", "NONE", "___BLANK", "BLANK"}
_MIRROR_NAMES = {"MIRROR", "MIRR", "REFL", "REFLECT", "REFLECTOR"}
_GLASS_CATALOGS = {"SCHOTT", "OHARA", "HOYA", "CDGM", "SUMITA", "HIKARI",
                   "NIKON", "OLYMPUS", "CORNING", "NHG"}


class UnsupportedFeatureError(ValueError):
    """模型里含有本项目的追迹器追不了的几何（非球面/倾斜/偏心/反射镜/非序列）。"""


@dataclass
class ImportReport:
    """一次导入的"体检报告"，最终写进 ``system.meta["import"]``。"""

    format: str
    path: str = ""
    units: str = "MM"
    scale: float = 1.0
    source_name: str = ""
    object_distance_mm: float | None = None
    wavelengths_nm: list[float] = field(default_factory=list)
    stop_surface: int | None = None
    stop_rule: str = ""
    epd_mm: float | None = None
    glass_renames: dict[str, str] = field(default_factory=dict)
    approximations: list[str] = field(default_factory=list)
    warnings: list[str] = field(default_factory=list)

    def warn(self, msg: str) -> None:
        if msg not in self.warnings:
            self.warnings.append(msg)

    def approximate(self, msg: str) -> None:
        if msg not in self.approximations:
            self.approximations.append(msg)

    def to_dict(self) -> dict:
        d: dict = {
            "format": self.format,
            "units": self.units,
            "unit_scale_to_mm": self.scale,
            "stop_surface": self.stop_surface,
            "stop_rule": self.stop_rule,
            "warnings": list(self.warnings),
            "approximations": list(self.approximations),
        }
        if self.path:
            d["file"] = self.path
        if self.source_name:
            d["source_name"] = self.source_name
        if self.object_distance_mm is not None:
            d["object_distance_mm"] = float(self.object_distance_mm)
        if self.wavelengths_nm:
            d["wavelengths_nm"] = [float(w) for w in self.wavelengths_nm]
        if self.epd_mm is not None:
            d["epd_mm"] = float(self.epd_mm)
        if self.glass_renames:
            d["glass_renames"] = dict(self.glass_renames)
        return d


# ---------------------------------------------------------------------- 数值 / 单位
def to_float(token, default=None) -> float:
    """把外部文件里的数字字符串转成 float；``default`` 为 None 时转换失败就抛错。"""
    try:
        text = str(token).strip()
        if text in ("", "-", "N/A", "NA"):
            raise ValueError(text)
        return float(text)
    except (TypeError, ValueError):
        if default is not None:
            return float(default)
        raise ValueError(f"无法解析为数值: {token!r}")


def looks_numeric(token) -> bool:
    try:
        float(str(token).strip())
    except (TypeError, ValueError):
        return False
    return True


def unit_scale(unit: str) -> float:
    """单位名 -> 换算到 mm 的比例（未知单位按 mm 处理）。"""
    key = str(unit or "MM").strip().upper().rstrip(".")
    return _UNIT_TO_MM.get(key, 1.0)


def clean_radius(radius, scale: float = 1.0):
    """把外部半径换算到 mm；近平面（|R| ≥ 1e8 mm）归一成 None。"""
    if radius is None:
        return None
    r = float(radius) * float(scale)
    if not np.isfinite(r) or abs(r) >= PLANE_RADIUS:
        return None
    return r


# ---------------------------------------------------------------------- 玻璃
def normalize_glass(tokens, *, glass_map: dict | None = None, strict: bool = True,
                    report: ImportReport | None = None) -> str:
    """把外部软件的材质写法归一成 ``lenssim.glass`` 能解析的名字。

    处理这几种常见写法：
      * ``AIR`` / ``VACUUM`` / ``___BLANK``            -> ``air``
      * ``SK16``                                      -> ``SK16``
      * ``SCHOTT SK16``（Zemax 带目录前缀）           -> ``SK16``
      * ``MIRROR`` / ``REFL``                         -> 抛 UnsupportedFeatureError
    无法解析且 ``strict=False`` 时降级成 ``air`` 并写进报告。
    """
    if isinstance(tokens, str):
        tokens = tokens.split()
    toks = [str(t).strip().strip("'\"") for t in tokens]
    named = [t for t in toks if t and t not in ("0", "-") and not looks_numeric(t)]
    if not named:
        return "air"
    full = " ".join(named)
    up = full.upper().replace(" ", "")

    if up in _AIR_NAMES:
        return "air"
    if any(t.upper() in _MIRROR_NAMES for t in named):
        raise UnsupportedFeatureError(
            f"材料写成了 '{full}'：本项目只追折射面，不支持反射镜/反射棱镜"
        )
    if glass_map:
        for key in (full, named[-1], named[0]):
            if key in glass_map:
                target = glass_map[key]
                if report is not None and target != full:
                    report.glass_renames[full] = target
                return target

    candidates = [full]
    candidates += [t for t in reversed(named) if t.upper() not in _GLASS_CATALOGS]
    for cand in candidates:
        for variant in (cand, cand.replace(" ", "-")):
            try:
                glass.index(variant, 587.5618)
            except Exception:
                continue
            if report is not None and variant != full:
                report.glass_renames[full] = variant
            return variant

    msg = (f"无法解析玻璃 '{full}'：光学目录里没有该材料。"
           f"可用 glass_map={{'{full}': 'N-BK7'}} 指定等价玻璃（见 scripts/12_import_lens.py）")
    if strict:
        raise ValueError(msg)
    if report is not None:
        report.warn(msg + "（已按 'air' 处理）")
    return "air"


# ---------------------------------------------------------------------- 面表收尾
def finalize_system(rows: list[dict], report: ImportReport, *, name: str = "",
                    source: str = "") -> LensSystem:
    """把各解析器产出的"半成品面表"补成合法的 ``LensSystem``。

    负责：口径缺省、像面补齐、光阑唯一化（必要时用 EPD 反解光阑口径）、
    把 ImportReport 塞进 ``system.meta["import"]``。
    """
    if not rows:
        raise ValueError("文件里没有任何面数据")

    surfs: list[Surface] = []
    for r in rows:
        ap = r.get("semi_aperture")
        if ap is None or not np.isfinite(float(ap)) or float(ap) <= 0:
            ap = NO_VIGNETTE
        surfs.append(
            Surface(
                radius=clean_radius(r.get("radius")),
                thickness=float(r.get("thickness", 0.0) or 0.0),
                glass=str(r.get("glass", "air") or "air"),
                semi_aperture=float(ap),
                is_stop=bool(r.get("is_stop", False)),
                is_image=bool(r.get("is_image", False)),
                comment=str(r.get("comment", "") or ""),
            )
        )

    if not surfs[-1].is_image:
        surfs.append(Surface(radius=None, thickness=0.0, glass="air",
                             semi_aperture=NO_VIGNETTE, is_image=True,
                             comment="像面（导入时自动补）"))

    # ---------------- 光阑：必须唯一 ----------------
    stops = [i for i, s in enumerate(surfs) if s.is_stop]
    if len(stops) > 1:
        for i in stops[1:]:
            surfs[i].is_stop = False
        report.warn(f"文件里标了 {len(stops)} 个 STOP（面 {stops}），只保留第 {stops[0]} 面")
        stops = stops[:1]
    if not stops:
        candidates = [(s.semi_aperture, i) for i, s in enumerate(surfs[:-1])
                      if s.semi_aperture < NO_VIGNETTE]
        if candidates:
            _, i = min(candidates)
            surfs[i].is_stop = True
            report.stop_rule = f"文件未标 STOP：取最小口径面（第 {i} 面）当光阑"
        else:
            surfs[0].is_stop = True
            report.stop_rule = "文件未标 STOP 且无口径数据：退化为第 0 面当光阑"
        report.warn(report.stop_rule)
    else:
        report.stop_rule = "文件中的 STOP 标记"
    report.stop_surface = next(i for i, s in enumerate(surfs) if s.is_stop)

    system = LensSystem(surfs, name=name or report.source_name or "imported", source=source)

    # ---------------- 只有 EPD、没有光阑口径时反解 ----------------
    si = report.stop_surface
    if report.epd_mm and surfs[si].semi_aperture >= NO_VIGNETTE:
        ys, _, _ = system.paraxial_ray(550.0, 1.0, 0.0, None)
        r_stop = 0.5 * float(report.epd_mm) * abs(float(ys[si]))
        system.set_stop_semi_aperture(r_stop)
        report.stop_rule += f"；光阑半口径按 EPD={report.epd_mm:.4f} mm 反解"
    elif report.epd_mm:
        # 已有口径：只做一致性提示，不覆盖文件里的数值
        ys, _, _ = system.paraxial_ray(550.0, 1.0, 0.0, None)
        r_stop = float(surfs[si].semi_aperture)
        epd_file = 2.0 * abs(r_stop / float(ys[si])) if float(ys[si]) else float("nan")
        if np.isfinite(epd_file) and abs(epd_file / report.epd_mm - 1.0) > 0.05:
            report.warn(
                f"文件声明的 ENPD={report.epd_mm:.4f} mm 与光阑口径反推的 {epd_file:.4f} mm "
                "相差超过 5%：以光阑口径为准"
            )

    wls = report.wavelengths_nm or [550.0]
    system.meta.update(
        {
            "prescription_from": f"import:{report.format}",
            "object_distance_mm": report.object_distance_mm,
            "wavelength_nm": float(wls[len(wls) // 2]),
            "import": report.to_dict(),
        }
    )
    return system