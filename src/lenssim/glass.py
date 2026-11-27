"""玻璃色散：优先使用 opticalglass 的官方目录，缺失时回退到内置 Sellmeier 系数。

本仓库内部的单位约定：
  * 波长：nm（对外接口，与 opticalglass 的 ``calc_rindex`` 一致）
  * 长度：mm
"""

from __future__ import annotations

import functools
import warnings

import numpy as np

# 内置兜底系数（Schott 目录的 Sellmeier 系数；B 无量纲，C 单位 µm^2）
# n^2 = 1 + sum(B_i * l^2 / (l^2 - C_i))
_FALLBACK_SELLMEIER = {
    "SK16": (
        (1.343177740, 0.241144399, 0.994317969),
        (0.007046873, 0.022900500, 92.7508526),
    ),
    "F2": (
        (1.345333590, 0.209073176, 0.937357162),
        (0.009977438, 0.047045076, 111.886764),
    ),
    "N-BK7": (
        (1.03961212, 0.231792344, 1.01046945),
        (0.00600069867, 0.0200179144, 103.560653),
    ),
    "N-SF5": (
        (1.52481889, 0.187085527, 1.42729015),
        (0.011254756, 0.0588995392, 129.141675),
    ),
}

_AIR_ALIASES = {"air", "vacuum", "", "none"}
# 解析目录的优先顺序；可用 set_preferred_catalogs() 改（做跨引擎数据一致性对比时有用）
_PREFERRED_CATALOGS: tuple[str, ...] = ("Schott", "Ohara", "Hoya", "CDGM", "Sumita", "Hikari")


def set_preferred_catalogs(order) -> None:
    """调整玻璃目录的搜索顺序，并清空已解析的缓存。

    例：`set_preferred_catalogs(("Hikari", "Schott"))` 会让 SK16 解析到 Hikari 目录的 SK16
    （optiland 自带数据库用的就是这一条），用于做"同一块玻璃"的跨引擎对比。
    """
    global _PREFERRED_CATALOGS
    _PREFERRED_CATALOGS = tuple(order)
    _SOURCES.clear()
    _RESOLVED.clear()
    _resolve_index_fn.cache_clear()

# 记录每种材料实际使用的数据来源，便于写进验证报告
_SOURCES: dict[str, str] = {}
_RESOLVED: dict[str, tuple[str, str]] = {}


def _sellmeier_from_constants(name: str):
    b, c = _FALLBACK_SELLMEIER[name.upper()]

    def index_fn(wl_nm):
        wl_um2 = (np.asarray(wl_nm, dtype=float) / 1000.0) ** 2
        n2 = np.ones_like(wl_um2)
        for bi, ci in zip(b, c):
            n2 = n2 + bi * wl_um2 / (wl_um2 - ci)
        return np.sqrt(n2)

    return index_fn


def _candidate_names(name: str) -> list[str]:
    """SK16 -> N-SK16（Schott 现行目录用 N- 前缀），反之亦然。"""
    out = [name]
    up = name.upper()
    if not up.startswith("N-"):
        out.append("N-" + name)
    else:
        out.append(name[2:])
    return out


@functools.lru_cache(maxsize=None)
def _resolve_index_fn(name: str):
    """返回 index_fn(wl_nm) -> n。"""
    try:
        from opticalglass import glassfactory  # type: ignore
    except Exception:  # pragma: no cover - opticalglass 未安装时走兜底
        glassfactory = None

    if glassfactory is not None:
        for cand in _candidate_names(name):
            for catalog in _PREFERRED_CATALOGS:
                try:
                    g = glassfactory.create_glass(cand, catalog)
                except Exception:
                    continue
                _SOURCES[name] = f"opticalglass:{catalog}/{cand}"
                _RESOLVED[name] = (catalog, cand)
                return lambda wl_nm: np.asarray(
                    g.calc_rindex(np.asarray(wl_nm, dtype=float)), dtype=float
                )

    for cand in _candidate_names(name):
        if cand.upper() in _FALLBACK_SELLMEIER:
            warnings.warn(
                f"opticalglass 无法解析玻璃 '{name}'，改用内置 Sellmeier 系数（仅供兜底）"
            )
            _SOURCES[name] = f"builtin-sellmeier:{cand}"
            return _sellmeier_from_constants(cand)

    raise KeyError(f"未知玻璃 '{name}'：opticalglass 与内置系数都没有该材料")


def material_source(name: str) -> str:
    if str(name).strip().lower() in _AIR_ALIASES:
        return "air"
    _resolve_index_fn(str(name))
    return _SOURCES.get(str(name), "unknown")


def material_note(name: str) -> str:
    """返回 'SK16 (opticalglass:Schott/N-SK16)' 这样的说明字符串。"""
    if str(name).strip().lower() in _AIR_ALIASES:
        return "air"
    return f"{name} ({material_source(str(name))})"


def resolve(name: str) -> tuple[str, str]:
    """返回 (目录名, 该目录里的玻璃名)，供 rayoptics/optiland 等外部库引用同一玻璃。"""
    _resolve_index_fn(str(name))
    if str(name) in _RESOLVED:
        return _RESOLVED[str(name)]
    # 走内置兜底时没有目录，返回 ('', name)
    return "", str(name)


def index(name: str, wl_nm) -> np.ndarray:
    """折射率。name 为 'air' 时返回 1；wl_nm 支持标量或数组。

    同一批光线通常是单色（或只有几个波长）：这里对"常值波长数组"走标量求值再广播，
    比把 1e6 个波长逐个算色散快两个数量级（大批量蒙特卡洛时是主要瓶颈之一）。
    """
    wl = np.asarray(wl_nm, dtype=float)
    if name is None or str(name).strip().lower() in _AIR_ALIASES:
        return np.ones(wl.shape)
    fn = _resolve_index_fn(str(name))
    if wl.size and wl.min() == wl.max():
        return np.full(wl.shape, float(fn(np.asarray(wl.max()))), dtype=float)
    return fn(wl)


def abbe(name: str) -> float:
    """阿贝数（d 线），用于报告与校核。"""
    nd = float(index(name, 587.5618))
    nF = float(index(name, 486.1327))
    nC = float(index(name, 656.2725))
    return (nd - 1.0) / (nF - nC)