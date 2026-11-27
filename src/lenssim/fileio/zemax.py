"""Zemax OpticStudio 顺序模型（文本 ``.zmx``）读写。

只解析"镜头数据编辑器"必需的那部分关键字：

    VERS / MODE / NAME / UNIT / ENPD(EPD) / WAVM
    SURF <n> { TYPE CURV DISZ GLAS DIAM FLAP STOP CONI PARM }

Zemax 的面编号里 **SURF 0 是物面**（它的 ``DISZ`` 就是物距），SURF 1 起是真正的
镜面，最后一个 SURF 是像面。导入时物面被丢掉（本项目的物面由物距参数给出），
像面则保留为最后一个面。

不支持（会抛 ``UnsupportedFeatureError``）：非球面（CONI≠0 / PARM≠0 / EVENASPH…）、
坐标断点与倾斜偏心（COORDBRK）、柱面/环曲面、非序列模式（MODE NONSEQ）。
"""

from __future__ import annotations

from pathlib import Path

import numpy as np

from .. import glass
from ..system import LensSystem
from ._util import (ImportReport, UnsupportedFeatureError, finalize_system,
                    normalize_glass, to_float, unit_scale)

# 面型 -> 中文说明（用于报错信息）
_UNSUPPORTED_TYPES = {
    "COORDBRK": "坐标断点（倾斜/偏心）",
    "TILT": "倾斜面",
    "DECENTER": "偏心面",
    "PARAXIAL": "近轴面",
    "EVENASPH": "偶次非球面",
    "ODDASPH": "奇次非球面",
    "POLY": "多项式非球面",
    "ZERNIKE": "Zernike 面",
    "BINARY": "二元面",
    "BINARY2": "二元面",
    "TOROIDAL": "环曲面",
    "CYLINDRICAL": "柱面",
    "REFLECT": "反射面",
    "NONSEQ": "非序列面",
    "DGRATING": "衍射光栅",
    "IRREGULAR": "不规则面",
}
_SUPPORTED_TYPES = {"", "STANDARD", "PLANE"}


def _strip_comment(line: str) -> str:
    """Zemax 的注释整行以 ``!`` 开头。"""
    s = line.strip()
    return "" if s.startswith("!") else s


def _unsupported(label: str, what: str, strict: bool, report: ImportReport) -> None:
    msg = f"{label} 是{what}，本项目只支持旋转对称的球面/平面"
    if strict:
        raise UnsupportedFeatureError(msg + "（可传 strict=False 强行近似为球面）")
    report.approximate(msg + "（已按同曲率半径的球面近似）")


def parse_zmx(text: str, *, strict: bool = True, glass_map: dict | None = None,
              scale: float = 1.0, source: str = "") -> LensSystem:
    """解析 ``.zmx`` 文本，返回 ``LensSystem``。"""
    report = ImportReport(format="zemax-zmx", path=source)
    unit = "MM"
    name = ""
    epd = None
    wls: list[float] = []
    blocks: dict[int, dict] = {}
    cur: dict | None = None
    unknown: set[str] = set()

    for raw in text.splitlines():
        line = _strip_comment(raw)
        if not line:
            continue
        toks = line.split()
        key = toks[0].upper()

        if key == "VERS":
            continue
        if key == "MODE":
            mode = toks[1].upper() if len(toks) > 1 else "SEQ"
            if mode != "SEQ":
                raise UnsupportedFeatureError(
                    f"只支持 Zemax 顺序模式（MODE SEQ），该文件是 MODE {mode}"
                )
            continue
        if key == "NAME":
            name = line[len(toks[0]):].strip().strip('"')
            report.source_name = name
            continue
        if key == "UNIT":
            unit = toks[1].upper() if len(toks) > 1 else "MM"
            continue
        if key in ("ENPD", "EPD"):
            epd = abs(to_float(toks[1], 0.0))
            continue
        if key in ("WAVM", "WAVL"):
            if len(toks) >= 3:
                wls.append(to_float(toks[2], 0.0) * 1000.0)  # Zemax 用 µm
            continue
        if key == "ENDP":
            break
        if key == "SURF":
            idx = int(to_float(toks[1], 0))
            cur = {"type": "", "curv": 0.0, "thickness": 0.0, "glass": [], "diam": None,
                   "stop": any(t.upper() == "STOP" for t in toks[2:]),
                   "conic": 0.0, "parms": {}, "comment": ""}
            blocks[idx] = cur
            continue
        if cur is None:
            unknown.add(key)
            continue

        if key == "TYPE":
            cur["type"] = toks[1].upper() if len(toks) > 1 else "STANDARD"
        elif key == "CURV":
            cur["curv"] = to_float(toks[1], 0.0)
        elif key == "DISZ":
            cur["thickness"] = to_float(toks[1], 0.0)
        elif key in ("GLAS", "GLASS"):
            cur["glass"] = toks[1:]
        elif key in ("DIAM", "SEMIDIA", "FLAP", "FLAR"):
            cur["diam"] = abs(to_float(toks[-1], 0.0))
        elif key == "CONI":
            cur["conic"] = to_float(toks[1], 0.0)
        elif key == "PARM":
            i = int(to_float(toks[1], 0))
            cur["parms"][i] = to_float(toks[2], 0.0)
        elif key == "STOP":
            cur["stop"] = True
        elif key == "COMM":
            cur["comment"] = line[len(toks[0]):].strip()
        else:
            unknown.add(key)

    if not blocks:
        raise ValueError(f"{source or 'ZMX 文件'} 里没有 SURF 段，无法识别为 Zemax 顺序模型")
    if unknown:
        report.warn("忽略未识别的 ZMX 关键字: " + ", ".join(sorted(unknown)[:12]))

    s = unit_scale(unit) * float(scale)
    report.units = unit
    report.scale = s
    report.wavelengths_nm = [w for w in wls if w > 0]
    if epd is not None:
        report.epd_mm = epd * s

    idxs = sorted(blocks)
    obj = blocks.pop(0, None)
    if obj is not None:
        idxs = [i for i in idxs if i != 0]
        d = float(obj["thickness"]) * s
        if np.isfinite(d) and 0.0 < d < 1.0e9:
            report.object_distance_mm = d
        if abs(float(obj.get("curv", 0.0))) > 1e-12:
            report.warn("物面在文件里是曲面；本项目把物面当平面处理，已忽略其曲率")
    if not idxs:
        raise ValueError(f"{source or 'ZMX 文件'} 只有物面，没有镜面")

    rows: list[dict] = []
    for i in idxs:
        b = blocks[i]
        label = f"Zemax 第 {i} 面"
        typ = str(b.get("type") or "").upper()
        if typ not in _SUPPORTED_TYPES:
            _unsupported(label, _UNSUPPORTED_TYPES.get(typ, f"面型 {typ}"), strict, report)
        if abs(float(b.get("conic", 0.0))) > 1e-12:
            msg = f"{label} 的圆锥系数 CONI={float(b['conic']):.6g}≠0，非球面不被支持"
            if strict:
                raise UnsupportedFeatureError(msg + "（可传 strict=False 近似为球面）")
            report.approximate(msg + "（已忽略圆锥系数）")
        nz = {k: v for k, v in (b.get("parms") or {}).items() if abs(float(v)) > 1e-12}
        if nz:
            msg = f"{label} 含非球面系数 PARM {sorted(nz)}，非球面不被支持"
            if strict:
                raise UnsupportedFeatureError(msg + "（可传 strict=False 近似为球面）")
            report.approximate(msg + "（已忽略非球面系数）")

        curv = float(b.get("curv", 0.0)) / s      # 曲率随单位换算
        radius = None if abs(curv) < 1e-12 else 1.0 / curv
        diam = b.get("diam")
        rows.append(
            {
                "radius": radius,
                "thickness": float(b.get("thickness", 0.0)) * s,
                "glass": normalize_glass(b.get("glass", []), glass_map=glass_map,
                                         strict=strict, report=report),
                "semi_aperture": None if diam is None else float(diam) * s,
                "is_stop": bool(b.get("stop")),
                "comment": str(b.get("comment") or ""),
            }
        )

    last = rows[-1]
    if last["radius"] is not None:
        report.warn(f"像面在文件里是 R={last['radius']:.4f} mm 的曲面；本项目按平面像面处理")
    last.update({"radius": None, "thickness": 0.0, "glass": "air", "is_image": True,
                 "comment": last["comment"] or "像面"})

    return finalize_system(rows, report, name=name, source=source or "zemax")


# ---------------------------------------------------------------------- 导出
def _fmt(v: float) -> str:
    # 12 位有效数字：半径 / 厚度往返一次后仍在 1e-9 mm 量级一致
    return f"{float(v):.12g}"


def format_zmx(system: LensSystem, *, object_distance_mm: float | None = None,
               wavelengths_nm=(550.0,)) -> str:
    """把 ``LensSystem`` 写成 Zemax 文本 ``.zmx``（便于拿到 OpticStudio 里复核）。"""
    wls = [float(w) for w in (wavelengths_nm or [550.0])]
    od = object_distance_mm
    if od is None:
        od = system.meta.get("object_distance_mm") or 300.0

    lines = [
        "VERS 190513 25 22 8500 0 0",
        "MODE SEQ",
        f"NAME {system.name or 'lenssim export'}",
        "UNIT MM X W X CM MR CPMM",
    ]
    for k, w in enumerate(wls, start=1):
        lines.append(f"WAVM {k} {w / 1000.0:.6f} 1.000000")

    # ENPD 只在光阑口径有限时才有意义（按主波长算，避免 480/650 nm 的色散把口径算歪）
    wl_ref = float(system.meta.get("wavelength_nm") or 550.0)
    try:
        si = system.stop_index
        ys, _, _ = system.paraxial_ray(wl_ref, 1.0, 0.0, None)
        r_stop = float(system.surfaces[si].semi_aperture)
        if 0.0 < r_stop < 1.0e3:
            epd = round(2.0 * abs(r_stop / float(ys[si])), 6)
            lines.append(f"ENPD {_fmt(epd)}")
    except Exception:  # 光阑/近轴异常时 ENPD 略去不影响几何
        pass

    lines += ["SURF 0", "  TYPE STANDARD", "  CURV 0", f"  DISZ {_fmt(float(od))}"]
    for i, sf in enumerate(system.surfaces):
        lines.append(f"SURF {i + 1}")
        lines.append("  TYPE STANDARD")
        if sf.is_plane:
            lines.append("  CURV 0")
        else:
            lines.append(f"  CURV {_fmt(1.0 / float(sf.radius))}")
        # 像面的 DISZ 无意义，写 0；其余面的 thickness 就是到下一面的距离
        lines.append(f"  DISZ {_fmt(0.0 if sf.is_image else float(sf.thickness))}")
        g = str(sf.glass or "air")
        if g.strip().lower() not in ("", "air", "vacuum") and not sf.is_image:
            try:
                nd = float(glass.index(g, 587.5618))
                vd = float(glass.abbe(g))
                lines.append(f"  GLAS {g} 0 0 {nd:.6f} {vd:.4f}")
            except Exception:
                lines.append(f"  GLAS {g} 0 0 0.0 0.0")
        if sf.semi_aperture < 1.0e3:
            lines.append(f"  DIAM {_fmt(float(sf.semi_aperture))}")
        if sf.is_stop:
            lines.append("  STOP")
        if sf.comment:
            lines.append(f"  COMM {sf.comment}")
    lines += ["ENDP", ""]
    return "\n".join(lines)


def read_zmx(path, **kwargs) -> LensSystem:
    """读入 ``.zmx`` 文件。编码优先 UTF-8，失败时按 latin-1 兜底。"""
    p = Path(path)
    raw = p.read_bytes()
    try:
        text = raw.decode("utf-8")
    except UnicodeDecodeError:
        text = raw.decode("latin-1")
    kwargs.setdefault("source", str(p))
    return parse_zmx(text, **kwargs)


def write_zmx(system: LensSystem, path, **kwargs) -> Path:
    p = Path(path)
    p.parent.mkdir(parents=True, exist_ok=True)
    p.write_text(format_zmx(system, **kwargs), encoding="utf-8", newline="\n")
    return p