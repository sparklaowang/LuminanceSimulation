"""lenssim: 一个极简的顺序光线追迹器 + 像面照度（辐射度）仿真工具。

模块划分
--------
glass       : 玻璃色散（opticalglass 优先，内置 Sellmeier 兜底）
system      : 面序列、近轴量、入瞳/出瞳、自动对焦
tracer      : numpy 向量化顺序追迹内核
spectrum    : 功率谱（SPD）与波长抽样
sources     : 点光源 / 朗伯面光源（瞄准入瞳的重要性抽样）
detector    : 像面分箱 -> 辐照度分布
analysis    : 弥散斑、圈入能量、Airy 参考、cos^4、能量校核
diffraction : OPD -> FFT 衍射 PSF（按需）
optics3d    : 带姿态的三维元件 + 非顺序（最近交点）追迹内核
spectrometer: Czerny-Turner 离轴布局解算 + 辐亮度定标抽样
"""

from .system import LensSystem, Surface
from .tracer import TraceResult, TraceSystem, trace
from .spectrum import Spectrum
from .sources import LambertianSource, PointSource
from .detector import Detector
from .optics3d import Element, System3D, Trace3D
from .spectrometer import CTDesign, Spectrometer, SlitBundle, build_bundle

# 外部模型读写（Zemax .zmx / CODE V .seq）
from .fileio import read_lens, write_lens

__all__ = [
    "LensSystem",
    "Surface",
    "TraceResult",
    "TraceSystem",
    "trace",
    "Spectrum",
    "PointSource",
    "LambertianSource",
    "Detector",
    "Element",
    "System3D",
    "Trace3D",
    "CTDesign",
    "Spectrometer",
    "SlitBundle",
    "build_bundle",
    "read_lens",
    "write_lens",
]

__version__ = "0.1.0"