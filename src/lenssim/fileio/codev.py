"""CODE V 顺序模型（``.seq`` 文本 / ``.len``）读写。

CODE V 的 ``.seq`` 是"命令流"：每条命令作用于**当前面**，也有 ``S3`` 这种显式
指定面号、以及一列数值对应连续面的写法。本项目解析下面这个常用子集：

    LEN / DIM / WL / REF / TITLE / EPD
    SO <n> / S <n>              指定当前面（面 0 是物面）
    RDY|RAD <r>                 曲率半径（RAD 也按半径处理）
    CUY|CURV <c>                曲率（半径 = 1/c）
    THI|THK <t>                 到下一面的距离
    GLA|GLASS <name>            材料
    SDY|DIA|APY|AP <r>          半口径
    STO|STOP                    该面是孔径光阑
    ASP / CON                   非球面（不支持）

``.len`` 是 CODE V 的二进制镜头文件，无法当文本解析——导入时会给出一条明确的
提示（请先在 CODE V 里 "File > Export > .seq"）。
"""

from __future__ import annotations

import re
from pathlib import Path

import numpy as np

from ..system import LensSystem
from ._util import (ImportReport, UnsupportedFeatureError, finalize_system,
                    normalize_glass, to_float, unit_scale)

_RADIUS_KEYS = {"RDY", "RAD", "YRD", "R"}
_CURV_KEYS = {"CUY", "CURV", "CURY"}
_THICK_KEYS = {"THI", "THK", "THICK"}
_GLASS_KEYS = {"GLA", "GLAS", "GLASS"}
_APERTURE_KEYS = {"SDY", "DIA", "DIAY", "APY", "AP", "SEMIDIA"}
_STOP_KEYS = {"STO", "STOP"}
_IGNORED = {
    "LEN", "DIM", "WL", "REF", "TITLE", "EPD", "ENPD", "FNO", "YMN", "XAN",
    "END", "SI", "AUT", "MRX", "MRS", "GLB", "GLOBAL", "DW", "VUY", "VLY",
    "YDE", "XDE", "ADE", "BDE", "CDE", "ZDE", "CIR", "FPR", "PRV", "DER",
    "DEF", "DSP", "DRA", "NAO", "NAI", "OBH", "OBY", "OBX", "PIM", "PIS",
    "SAR", "SAS", "COM", "ENV", "INS", "WTF", "WTR", "WWF", "WWN", "BAD",
}

_INDEX_RE = re.compile(r"^[Ss](-?\d+)$")
_RANGE_RE = re.compile(r"^[Ss](-?\d+)\.\.[Ss]?(-?\d+)$")
_NUMBER_RE = re.compile(r"[-+]?\d*\.?\d+(?:[eE][-+]?\d+)?")


def _clean(line: str) -> str:
    """去掉 CODE V 的行内注释（``!`` 起头）与首尾空白。"""
    return line.split("!", 1)[0].strip()


def _parse_args(toks: list[str], cur: int):
    """从参数里拆出显式面号 / 面号范围 / 数值。

    返回 ``(indices, values, base)``：``base`` 非空表示碰到了 ``S1..S-1`` 这种
    “到最后一个面”的开放区间——此时不给 indices，交给值的个数来展开。
    """
    indices: list[int] = []
    values: list[str] = []
    base: int | None = None
    for t in toks:
        m = _INDEX_RE.match(t)
        if m:
            indices.append(int(m.group(1)))
            continue
        m = _RANGE_RE.match(t)
        if m:
            a, b = int(m.group(1)), int(m.group(2))
            if b < 0:                      # S1..S-1：最后一个面在解析前未知
                base = a
            else:
                step = 1 if b >= a else -1
                indices.extend(range(a, b + step, step))
            continue
        if t in ("..", "..."):
            continue
        values.append(t)
    return indices, values, base


def parse_seq(text: str, *, strict: bool = True, glass_map: dict | None = None,
              scale: float = 1.0, source: str = "") -> LensSystem:
    """解析 CODE V ``.seq`` 文本，返回 ``LensSystem``。"""
    report = ImportReport(format="codev-seq", path=source)
    unit = "MM"
    title = ""
    epd = None
    wls: list[float] = []
    surfs: dict[int, dict] = {}
    seen: dict[int, set[str]] = {}
    cur = 0
    unknown: set[str] = set()

    def surf(i: int) -> dict:
        d = surfs.setdefault(i, {"radius": None, "thickness": 0.0, "glass": [],
                                 "semi_aperture": None, "stop": False,
                                 "conic": 0.0, "comment": ""})
        seen.setdefault(i, set())
        return d

    def advance(key: str) -> int:
        """顺序写法：同一个量第二次出现在当前面，就翻到下一个面。"""
        nonlocal cur
        if key in seen.get(cur, set()):
            cur += 1
        return cur

    def assign(field: str, key: str, values: list[str], indices: list[int]) -> None:
        """把一条命令的值分配到面。"""
        nonlocal cur
        if not values:
            return
        if indices:
            targets = indices
        elif len(values) > 1:
            targets = list(range(cur, cur + len(values)))   # 列写法：一排数值对应连续面
        else:
            targets = [advance(key)]
        for k, idx in enumerate(targets):
            val = values[min(k, len(values) - 1)]
            d = surf(idx)
            if field == "radius":
                d["radius"] = to_float(val, 0.0)
            elif field == "curv":
                c = to_float(val, 0.0)
                d["radius"] = None if abs(c) < 1e-12 else 1.0 / c
            elif field == "thickness":
                d["thickness"] = to_float(val, 0.0)
            elif field == "aperture":
                d["semi_aperture"] = abs(to_float(val, 0.0))
            seen.setdefault(idx, set()).add(key)
        if not indices:
            cur = targets[-1]

    for raw in text.splitlines():
        line = _clean(raw)
        if not line:
            continue
        toks = line.split()
        key = toks[0].upper()
        rest = toks[1:]

        if key.startswith("SO..") or key.startswith("S.."):
            cur = 0
            continue
        if key in ("SO", "S", "SI"):
            nums = [t.split("..")[0] for t in rest if re.match(r"^-?\d+", t)]
            if nums:
                cur = int(nums[0])
            continue
        if key == "DIM":
            unit = rest[0].upper() if rest else "MM"
            continue
        if key == "WL":
            for t in rest:
                if re.fullmatch(r"[-+]?\d*\.?\d+(?:[eE][-+]?\d+)?", t):
                    v = float(t)
                    wls.append(v * 1000.0 if v <= 10.0 else v)   # µm 为主，兼容 nm 写法
            continue
        if key == "TITLE":
            title = line[len(toks[0]):].strip().strip("'\"")
            report.source_name = title
            continue
        if key in ("EPD", "ENPD"):
            if rest:
                epd = abs(to_float(rest[0], 0.0))
            continue
        if key in ("YDE", "XDE", "ADE", "BDE"):
            msg = f"文件里有偏心/倾斜命令 {key}，本项目只支持共轴系统"
            if strict:
                raise UnsupportedFeatureError(msg + "（可传 strict=False 忽略这些量）")
            report.approximate(msg + "（已忽略）")
            continue
        if key in ("ASP",):
            msg = "文件里有非球面命令 ASP，本项目只支持球面/平面"
            if strict:
                raise UnsupportedFeatureError(msg + "（可传 strict=False 近似为球面）")
            report.approximate(msg + "（已近似为球面）")
            continue
        if key in ("CON", "K"):
            d = surf(cur)
            d["conic"] = to_float(rest[0], 0.0) if rest else 0.0
            if abs(d["conic"]) > 1e-12:
                msg = f"CODE V 第 {cur} 面的圆锥系数 {d['conic']:.6g}≠0，非球面不被支持"
                if strict:
                    raise UnsupportedFeatureError(msg + "（可传 strict=False 近似为球面）")
                report.approximate(msg + "（已忽略圆锥系数）")
            continue

        field = None
        if key in _RADIUS_KEYS:
            field = "radius"
        elif key in _CURV_KEYS:
            field = "curv"
        elif key in _THICK_KEYS:
            field = "thickness"
        elif key in _GLASS_KEYS:
            field = "glass"
        elif key in _APERTURE_KEYS:
            field = "aperture"
        elif key in _STOP_KEYS:
            field = "stop"
        if field is None:
            if key not in _IGNORED:
                unknown.add(key)
            continue

        indices, values, base = _parse_args(rest, cur)
        if base is not None and not indices:
            cur = base
        if field == "stop":
            for idx in (indices if indices else [cur]):
                surf(idx)["stop"] = True
            if indices:
                cur = indices[-1]
            continue
        if field == "glass":
            # GLA 行可能带 "SCHOTT"、制造码等附加 token，整行交给 normalize_glass 挑
            names = [v for v in values if not _NUMBER_RE.fullmatch(v)]
            if indices:
                targets = indices
            else:
                targets = [advance(key)]
                cur = targets[0]
            for idx in targets:
                surf(idx)["glass"] = names or values
                seen.setdefault(idx, set()).add(key)
            continue
        assign(field, key, values, indices)

    if not surfs:
        raise ValueError(f"{source or 'SEQ 文件'} 里没有任何面数据（RDY/THI/GLA）")
    if unknown:
        report.warn("忽略未识别的 CODE V 命令: " + ", ".join(sorted(unknown)[:12]))

    s = unit_scale(unit) * float(scale)
    report.units = unit
    report.scale = s
    report.wavelengths_nm = [w for w in wls if w > 0]
    if epd is not None:
        report.epd_mm = epd * s
    if title:
        report.source_name = title

    idxs = sorted(surfs)
    if 0 in surfs:                     # 面 0 = 物面
        d = float(surfs[0]["thickness"]) * s
        if np.isfinite(d) and 0.0 < d < 1.0e9:
            report.object_distance_mm = d
        idxs = [i for i in idxs if i != 0]
    if not idxs:
        raise ValueError(f"{source or 'SEQ 文件'} 只有物面，没有镜面")

    rows: list[dict] = []
    for i in idxs:
        b = surfs[i]
        radius = b["radius"]
        if radius is not None:
            radius = float(radius) * s
            if not np.isfinite(radius) or abs(radius) >= 1.0e8:
                radius = None
        rows.append(
            {
                "radius": radius,
                "thickness": float(b["thickness"]) * s,
                "glass": normalize_glass(b["glass"], glass_map=glass_map,
                                         strict=strict, report=report),
                "semi_aperture": None if b["semi_aperture"] in (None, 0.0)
                                 else float(b["semi_aperture"]) * s,
                "is_stop": bool(b["stop"]),
                "comment": str(b["comment"] or ""),
            }
        )

    # 最后一个面若是"平面 + 无厚度"，说明文件显式写了像面；否则自动补一个
    last = rows[-1]
    if last["radius"] is None and abs(last["thickness"]) < 1e-12 and len(rows) > 1:
        last.update({"thickness": 0.0, "glass": "air", "is_image": True,
                     "comment": last["comment"] or "像面"})
    else:
        rows.append({"radius": None, "thickness": 0.0, "glass": "air",
                     "semi_aperture": None, "is_stop": False, "is_image": True,
                     "comment": "像面"})
        report.warn("文件没有显式像面：按最后一个镜面的厚度补出了像面")

    return finalize_system(rows, report, name=title, source=source or "codev")


# ---------------------------------------------------------------------- 导出
def _fmt(v: float) -> str:
    return f"{float(v):.12g}"


def format_seq(system: LensSystem, *, object_distance_mm: float | None = None,
               wavelengths_nm=(550.0,)) -> str:
    """把 ``LensSystem`` 写成 CODE V ``.seq`` 命令流。"""
    wls = [float(w) for w in (wavelengths_nm or [550.0])]
    od = object_distance_mm
    if od is None:
        od = system.meta.get("object_distance_mm") or 300.0

    lines = [
        "LEN NEW",
        "DIM MM",
        " ".join(["WL"] + [f"{w / 1000.0:.6f}" for w in wls]),
        "REF 1",
        f"TITLE '{system.name or 'lenssim export'}'",
    ]
    wl_ref = float(system.meta.get("wavelength_nm") or 550.0)
    try:
        si = system.stop_index
        ys, _, _ = system.paraxial_ray(wl_ref, 1.0, 0.0, None)
        r_stop = float(system.surfaces[si].semi_aperture)
        if 0.0 < r_stop < 1.0e3:
            epd = round(2.0 * abs(r_stop / float(ys[si])), 6)
            lines.append(f"EPD {_fmt(epd)}")
    except Exception:
        pass

    lines += ["SO 0 0", "  RDY 1.0E+10", f"  THI {_fmt(float(od))}"]
    for i, sf in enumerate(system.surfaces):
        lines.append(f"S {i + 1}")
        lines.append("  RDY 1.0E+10" if sf.is_plane else f"  RDY {_fmt(float(sf.radius))}")
        lines.append(f"  THI {_fmt(0.0 if sf.is_image else float(sf.thickness))}")
        g = str(sf.glass or "air")
        if g.strip().lower() not in ("", "air", "vacuum") and not sf.is_image:
            lines.append(f"  GLA {g}")
        if sf.semi_aperture < 1.0e3:
            lines.append(f"  SDY {_fmt(float(sf.semi_aperture))}")
        if sf.is_stop:
            lines.append("  STO")
    lines += ["END", ""]
    return "\n".join(lines)


def read_seq(path, **kwargs) -> LensSystem:
    """读入 ``.seq`` / ``.len`` 文件（``.len`` 为二进制时给出明确提示）。"""
    p = Path(path)
    raw = p.read_bytes()
    try:
        text = raw.decode("utf-8")
    except UnicodeDecodeError:
        try:
            text = raw.decode("gbk")
        except UnicodeDecodeError:
            raise UnsupportedFeatureError(
                f"{p.name} 不是文本格式：CODE V 的 .len 是二进制镜头文件，"
                "请先在 CODE V 里导出为 .seq（File > Export > Code V Sequence）"
            ) from None
    if "\x00" in text or sum(1 for ch in text[:2000] if not ch.isprintable() and ch not in "\r\n\t") > 50:
        raise UnsupportedFeatureError(
            f"{p.name} 看起来是二进制文件（.len 是 CODE V 私有格式）。"
            "请先在 CODE V 里导出为 .seq 再导入"
        )
    upper = text.upper()
    if not any(k in upper for k in ("RDY", "THI", "GLA")):
        raise ValueError(f"{p.name} 里找不到 RDY/THI/GLA，无法识别为 CODE V 顺序模型")
    kwargs.setdefault("source", str(p))
    return parse_seq(text, **kwargs)


def write_seq(system: LensSystem, path, **kwargs) -> Path:
    p = Path(path)
    p.parent.mkdir(parents=True, exist_ok=True)
    p.write_text(format_seq(system, **kwargs), encoding="utf-8", newline="\n")
    return p