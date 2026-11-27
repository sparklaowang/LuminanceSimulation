"""外部光学设计软件模型读写：把 Zemax / CODE V 的处方转成 ``LensSystem``。

支持
----
==============  ============================================  ==========================
后缀            格式                                           关键字子集
==============  ============================================  ==========================
``.zmx``        Zemax OpticStudio 顺序模式（文本）             SURF/CURV/DISZ/GLAS/DIAM/STOP
``.seq``        CODE V 序列文件（命令流文本）                  RDY/THI/GLA/SDY/STO
``.len``        CODE V 镜头文件（通常是二进制，会给出提示）    —
``.json``       本仓库自己的处方                               `lenssim-lens-v1`
==============  ============================================  ==========================

用法
----
    from lenssim.fileio import read_lens, write_lens

    system = read_lens("data/import/cooke_triplet.zmx")   # 自动按后缀分派
    print(system.paraxial_data(550.0, 300.0)["efl"])
    write_lens(system, "out/cooke.seq")                   # 反向导出，便于回原软件复核

转换原则
--------
* 只认**旋转对称球面/平面**：非球面（CONI/PARM/ASP）、倾斜偏心（COORDBRK/YDE…）、
  反射镜（MIRROR/REFL）一律抛 :class:`UnsupportedFeatureError` —— 与其悄悄当成球面
  算出一个漂亮的错数，不如明确失败；确需近似时传 ``strict=False``，近似项会写进
  ``system.meta["import"]["approximations"]``。
* 长度自动换算成 mm（MM/CM/M/INCH），波长统一成 nm；面 0 是物面（只取它的厚度当
  物距），像面永远是最后一个面。
* 口径缺省为"不遮挡"；光阑按文件里的 STOP 标记，没有标记时取**最小口径面**，
  只有 EPD 没有口径时用 EPD 反解。
* 玻璃名走 :mod:`lenssim.glass` 的目录查找，Zemax 的 ``SCHOTT SK16`` 这类写法会
  自动挑能解析的 token；解析不了可以用 ``glass_map={"XYZ": "N-SK16"}`` 显式映射。
"""

from __future__ import annotations

from pathlib import Path

from ..system import LensSystem
from . import codev, zemax
from ._util import ImportReport, UnsupportedFeatureError

SUFFIXES = {
    ".zmx": "zemax",
    ".seq": "codev",
    ".len": "codev",
    ".json": "lenssim",
}


def detect_format(path) -> str:
    """按后缀判断格式；未知后缀时按内容猜（ZMX 有 VERS/MODE/SURF，SEQ 有 RDY/THI）。"""
    p = Path(path)
    fmt = SUFFIXES.get(p.suffix.lower())
    if fmt:
        return fmt
    try:
        head = p.read_text(encoding="utf-8", errors="ignore")[:4000].upper()
    except OSError:
        head = ""
    if "MODE SEQ" in head or "VERS " in head:
        return "zemax"
    if "RDY" in head or "DIM MM" in head:
        return "codev"
    raise ValueError(
        f"无法判断 {p.name} 的格式：请使用 .zmx（Zemax）/ .seq（CODE V）/ .json（本仓库）"
    )


def read_lens(path, *, strict: bool = True, glass_map: dict | None = None,
              scale: float = 1.0) -> LensSystem:
    """读入一个镜头模型，返回 ``LensSystem``。

    Parameters
    ----------
    path
        ``.zmx`` / ``.seq`` / ``.len`` / ``.json``。
    strict
        ``True``（默认）遇到非球面/倾斜/反射等不支持的面直接报错；
        ``False`` 时近似成球面并把近似项记录进 ``meta``。
    glass_map
        玻璃名映射，例如 ``{"SK16_OHARA": "N-SK16"}``。
    scale
        除文件单位之外的额外缩放（例如把整个系统放大 2 倍传 2.0）。
    """
    p = Path(path)
    fmt = detect_format(p)
    if fmt == "zemax":
        return zemax.read_zmx(p, strict=strict, glass_map=glass_map, scale=scale)
    if fmt == "codev":
        return codev.read_seq(p, strict=strict, glass_map=glass_map, scale=scale)
    system = LensSystem.from_json(p)
    system.source = system.source or str(p)
    return system


def write_lens(system: LensSystem, path, *, fmt: str | None = None, **kwargs) -> Path:
    """导出模型；``fmt`` 缺省时按后缀判断（``zmx`` / ``seq`` / ``json``）。"""
    p = Path(path)
    kind = fmt or SUFFIXES.get(p.suffix.lower()) or p.suffix.lstrip(".")
    if kind in ("zemax", "zmx"):
        return zemax.write_zmx(system, p, **kwargs)
    if kind in ("codev", "seq"):
        return codev.write_seq(system, p, **kwargs)
    if kind in ("json", "lenssim"):
        p.parent.mkdir(parents=True, exist_ok=True)
        import json

        p.write_text(json.dumps(system.to_dict(), ensure_ascii=False, indent=2, default=float),
                     encoding="utf-8")
        return p
    raise ValueError(f"不支持导出格式 '{kind}'：可选 zmx / seq / json")


__all__ = [
    "ImportReport",
    "SUFFIXES",
    "UnsupportedFeatureError",
    "detect_format",
    "read_lens",
    "write_lens",
    "zemax",
    "codev",
]