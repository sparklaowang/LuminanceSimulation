# Czerny-Turner 光谱仪

## 6.12 离轴 + 非顺序追迹（`scripts/13_ct_spectrometer.py`）

前面 §6.1–6.11 全部走 `tracer.py` 的**共轴顺序**内核（球心在光轴上、面按厚度串联、旋转对称）。
C-T 光谱仪是离轴、非旋转对称的：两块凹面镜各自倾斜，“W” 形折转，中间夹一块平面反射光栅。
为此新增了 `optics3d.py`：每个元件带完整姿态 `(x, z, ry)` 与局部分径，元件类型支持
球面/平面镜、平面反射光栅、探测面；光路顺序可选 `order="sequential"`（确定序列）或
`order="nearest"`（每步对所有元件求最近交点，真正的非顺序）。

布局的解析构造（`spectrometer.py`）：光栅顶点在原点、法线 +z；主光线以 α 入射、按
`sinα + sinβ = mλ/d` 衍射；两块镜子的**顶点就取主光线落点、孔径以落点为中心**，
于是主光线必过口径中心，离轴量完全由 `offaxis_deg` 控制；狭缝精确落在 M1 前焦面
（|S−M1| = f）所以 M1 出射严格准直；焦面距离由 `autofocus()` 按最小谱线宽度扫描确定。

| 项目 | 值 |
|---|---|
| 结构 | f = 100 mm ×2（f/5.6，光束半径 9 mm）；平面光栅 600 g/mm，m=1，α=30° |
| 关键点（xz, mm） | 狭缝 (−39.5, −12.9) → M1 (−50.0, 86.6) → 光栅 (0, 0) → M2 (17.0, 98.5) → 焦面 (40.6, 5.5) |
| 线性色散 | **−16.76 nm/mm**（R² = 0.999997；解析值 −16.66，差值来自臂长 f 与切向焦距 f·cos12° 之差） |
| 谱线宽度 | 550 nm 处 FWHM **0.76 nm**（R ≈ 724）；全波段中位 1.20 nm，最差 2.38 nm（400 nm 端彗差） |
| 狭缝几何极限 | 0.34 nm —— 全波段是**像差受限**，不是狭缝受限 |
| 渐晕 | 逐面 12000/12000 全命中；透过率 0.6769 = 0.95² × 0.75，与理想值逐位相等 |
| 2856 K 定标 | 入射 0.1564 mW → 焦面 0.1059 mW；峰值辐照度 **5.15 W/m²**（= 6.15 W/(m²·nm)）≈ **1650 lx** |
| 交叉自检 | 反向追迹（焦面 → M2 → 光栅 → M1 → 狭缝）残差 **1.5–15 µm**；`order="nearest"` 与 `sequential` 的透过率/色散/FWHM 完全一致 |

![C-T 光路](../../results/ct_spectrometer/ct_layout.png)

灰色是光栅之前的光路（与波长无关），彩色是按波长着色的色散光束。

![焦面辐照度](../../results/ct_spectrometer/ct_focal_irradiance.png)

左：焦面辐照度地图（W/m²，2856 K 积分）；右：沿色散方向积分后的谱线功率密度。
谱线在 v 方向被拉高到 ±2.3 mm，这是 C-T 固有的**离轴像散**（切向/弧矢焦距差 2.2%），
对光谱分辨率无影响，但会把能量摊薄——这是这类仪器真实的像差特征，并非实现缺陷。

![光谱响应](../../results/ct_spectrometer/ct_spectrum.png)

左：焦面 dP/dλ 与黑体辐亮度**完全重合**，说明光学系统没有选择性损耗（镀膜与光栅效率
均按常数建模）。中：谱线 FWHM，虚线是狭缝几何极限。右：线性色散拟合后的波长标定残差，
两端 ±0.4 nm，来自 `dβ/dλ = m/(d cos β)` 随 β 变化的固有非线性。

```powershell
conda run -n lenssim python scripts/13_ct_spectrometer.py                       # 默认 2856 K
conda run -n lenssim python scripts/13_ct_spectrometer.py --trace-order nearest # 非顺序对照
conda run -n lenssim python scripts/13_ct_spectrometer.py --groove 1200 --focal 150 --out ct_1200
```

> **相对 optiland 的定位**（不是“替代”）：optiland 0.6.3 的**序贯**分支有 `Optic.trace`、
> 优化器、像差/MTF/公差分析，这些本仓库一律不重造。它的 `nonsequential`（NSQ）子包能做到
> “最近交点 + 散射 BSDF + 镀膜 + 体积吸收 + lux 单位 + torch 可微”，比这里的 `optics3d`
> **完整得多**；但 0.6.3 上的 NSQ 有两个硬约束：
>
> 1. 它是**预发布**（模块 docstring 明写 “never shipped in an official release, the public API
>    may still change without a deprecation cycle”）；
> 2. 组件只有 `Lens`/`Mirror`/`Doublet`/`Reflective`/`Refractive`/`Volume`/`Absorbing`，
>    **没有光栅**——所以 C-T 光谱仪在 NSQ 里搭不起来。
>
> 本实现补的就是这两条：一个 API 稳定的、带平面反射光栅的、与仓库既有共轴 pipeline
> **共用同一套辐射度定标**的 3D 内核。代价明确：没有优化器，没有 BSDF/镀膜/体积吸收，
> 面型只有球面/平面 + 平面光栅。做**设计**（优化、像差、公差）请用 optiland/Zemax；
> 做**已设计系统的光度学蒙特卡洛**（尤其是带光栅的离轴系统）才是这一层的价值。
>
> 几何原语都与 optiland 0.6.3 对过：光栅方程 `gratingdiffract` 数值一致、倾斜坐标系与
> `CoordinateSystem` 同为 Rz·Ry·Rx（角度制为弧度）、离轴凹面镜的反射/聚焦方向逐位一致。

---

返回 [结果索引](README.md) · [README](../../README.md)