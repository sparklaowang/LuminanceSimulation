> **声明：本项目完全由 DSV4-Flash 完成开发。**

# 相机镜头像面照度仿真：自研光线追迹器 + 开源件校验

**简体中文** · [English](README.en.md)

用 Python 从零实现一个**顺序光线追迹内核**，再用它仿真一颗公开的通用镜头
（Cooke 三片式，f≈50 mm、NA=0.1、覆盖 135 幅面）在 **300 mm 工作距**下对
**点光源（合焦）** 与 **朗伯面光源** 成像时的像面照度分布。

处方、玻璃色散、近轴量与交叉校验全部复用开源件（`opticalglass` / `rayoptics` / `optiland`），
只有"任意方向、任意权重、上千万条光线的蒙特卡洛辐照度引擎"是自研的——这正是现成库给不了的能力。

除共轴顺序系统外，仓库还提供一条**离轴、非旋转对称、可非顺序**的 3D 光路
（`optics3d.py` + `spectrometer.py`），用来仿真标准 Czerny-Turner 光谱仪在 2856 K
光源下焦面辐照度（[§6.12](DOC/results/ct-spectrometer.md)）。

---

## 1. 结论速览

| 项目 | 结果 |
|---|---|
| 镜头 | Cooke 三片式（SK16/F2/SK16），EFL = **50.0000 mm**，无限远 F/# = **5.0000**（EPD 10 mm） |
| 工作点 | 物距 300 mm（前顶点起算）→ 像距 **51.69 mm**（几何最佳焦，近轴 51.93 mm），放大率 **m = −0.1904** |
| 像方孔径 | 近轴 NA′ = **0.0843**（工作 F/# = 5.93，因为 300 mm 处是有限共轭）；由实测照度反推的等效 NA′ = 0.0831 |
| Airy 极限 | 首暗环半径 **3.98 µm**（直径 7.96 µm，λ=550 nm） |
| 点光源（合焦） | 几何弥散斑 RMS **4.48 µm**、最大 8.4 µm；Airy 半径内只圈入 **45.3%**；衍射最佳焦比几何最佳焦**前移 0.30 mm**，Strehl = **0.35**、RMS 波像差 0.176 λ |
| 大面积朗伯源 | 轴上 **2.1715e−2 W/m²**（= 近轴理论 πL·sin²u′ 的 **97.3%**）；0.7 视场 RI **93.5%**、全视场（21.3 mm）RI **84.0%** |
| cos⁴ 定律 | 小孔径极限（光阑缩到 1/5）实测 RI = **74.7%**，理论 cos⁴ = 75.4% —— 大批量复现了小孔径极限；全孔径下 RI 明显高于 cos⁴（介于 cos² 与 cos⁴ 之间） |
| 圆盘源（Ø150 mm） | 像盘半径 **14.207 mm** vs 理论 \|m\|·R = 14.277 mm（−0.5%），盘内照度 = 理论 96.0% |
| 发光特性对比（[§6.6](DOC/results/emission-stray.md)） | 同一圆盘改成 NA=0.01 窄发散角后：中心照度 0.41×、成像总功率 **1/519**、光斑从 Ø28 mm 缩到 Ø~1.5 mm；**去掉围挡时直射光功率分别是成像光的 5.6×（朗伯）/ 8.0×（窄角）**，装环形挡板后直射分量恒为 0 |
| 校验 | 解析自检 6/6；与 rayoptics 逐光线 7 个面交点偏差 **2.7e−10 µm**；与 optiland 的 EFL/F#/EPD/主面/点列图一致（点列图 Δ≤0.05 µm） |
| 光谱仪（[§6.12](DOC/results/ct-spectrometer.md)） | 标准 Czerny-Turner（f=100×2，600 g/mm，α=30°，离轴 12°）：色散 **−16.76 nm/mm**、550 nm 处 FWHM **0.76 nm**（R≈724）；2856 K 照射下焦面峰值辐照度 **5.15 W/m²**（≈1650 lx），透过率 0.6769 与理想值逐位相等 |

> 一句话物理结论：这颗镜头在 300 mm 处（0.19×）已经**不再是衍射受限**——轴向 Strehl 只有 0.35，
> 主要残差是从无限远共轭"借用"到有限共轭后未校正的球差；但它对朗伯面光源的**照度均匀性**很好，
> 相对照度到画幅角（21.6 mm）仍有 84%，比理想薄透镜的 cos⁴（73%）更平。

---

## 2. 目录结构

```
LuminanceSimulate/
├─ environment.yml / requirements.txt   # conda 环境（lenssim）
├─ data/cooke_triplet_f50.json          # 镜头处方 + 出处 + 光阑/半口径 + 对焦记录
├─ data/lenses/                         # **镜头库**（公开处方的转换版：广角/鱼眼/Petzval/双高斯/投影）
│  ├─ index.json                        # 索引：来源、f/EPD/视场、校验偏差
│  └─ wide_angle_100fov.json …          # 每个处方一个 JSON（schema: lenssim-lens-v1）
├─ data/spectra/*.csv                   # 示例 SPD（illuminant A 2856K、F/d/C 三线）
├─ data/import/                         # 外部模型示例（Zemax .zmx / CODE V .seq），供导入自检与对照
├─ configs/                             # 场景配置文件（YAML，可改成 JSON）
│  ├─ scene_disc_emission.yaml          # 圆盘：朗伯 vs NA=0.01 + 遮挡屏 ON/OFF 对比
│  ├─ scene_illumination.yaml           # 135 全画幅大面积朗伯源 + 镜筒遮光罩
│  ├─ scene_near_field.yaml             # 近场大光源（Ø400 + Ø600 挡板），2e9 条高精度
│  ├─ scene_defocus.yaml                # 虚焦切片：物在 −60、接收面仍在 z=69.66
│  └─ scene_defocus2.yaml               # 虚焦 2：物贴到 −5（焦距内），接收面同为 z=69.66
├─ src/lenssim/
│  ├─ glass.py       # 玻璃色散（opticalglass 优先，内置 Sellmeier 兜底；可切换目录优先级）
│  ├─ system.py      # 面序列、近轴 y-ν、入瞳/出瞳、自动对焦、EPD 反解
│  ├─ tracer.py      # 顺序追迹：trace() 批量驱动 + _trace_chunk() numpy 矢量内核（reference 实现）
│  ├─ tracer_numba.py# 同一物理的 jit 内核（逐光线标量寄存器，约 5x 快）；engine='auto' 时默认走这条
│  ├─ baffle.py      # 遮挡屏几何：环形挡板 / 圆盘 / 镜筒，线段拦截判定
│  ├─ spectrum.py    # 功率谱 SPD（mono / fdc / planck / CSV）与逐光线波长抽样
│  ├─ sources.py     # 点光源、朗伯面光源 / 窄发散角面光源（瞄准入瞳 / 锥内均匀抽样）
│  ├─ detector.py    # 像面分箱 → 辐照度 [W/m²]、计数、噪声估计、分波长通道
│  ├─ simulate.py    # 蒙特卡洛主流程（分块、能量核算、分波长统计、挡板统计）
│  ├─ straylight.py  # 直射杂光（绕过镜头直接打到像面）的解析估算（可见挡板）
│  ├─ scene.py       # 场景配置文件的解析/校验 → LensSystem/光源/接收体/挡板
│  ├─ analysis.py    # RMS 弥散斑、圈入能量、Airy 解析式、cos⁴/cos²、平面拟合
│  ├─ diffraction.py # 光阑网格瞄准 → OPD → 光瞳函数 FFT → 衍射 PSF/Strehl（按需）
│  ├─ optics3d.py    # 带姿态的三维元件 + 非顺序（最近交点）追迹内核：离轴镜 / 平面光栅
│  ├─ spectrometer.py# Czerny-Turner 布局解析解算 + 面积×立体角辐亮度定标抽样
│  └─ fileio/        # 外部模型读写：Zemax .zmx / CODE V .seq（__init__ / zemax / codev / _util）
├─ scripts/
│  ├─ 00_selftest.py           # 解析自检（Snell/球面焦点/Airy/朗伯总功率/窄角度源）
│  ├─ 00_make_spectra.py       # 生成 data/spectra/*.csv 示例 SPD
│  ├─ 00_fetch_prescription.py # 从 optiland 公开样例导出处方（不可用时用内置常量）+ 定光阑/半口径 + 对焦
│  ├─ 01_validate_system.py    # 近轴判据 + rayoptics/optiland 交叉校验 + 辐射度判据
│  ├─ 02_point_source.py       # 点光源（合焦）照度 + 可选衍射 PSF
│  ├─ 03_area_source.py        # 朗伯面光源（大面积 / 圆盘）照度与相对照度
│  ├─ 04_draw_layout.py        # 光路图
│  ├─ 05_make_report.py        # 汇总 results/report.md
│  ├─ 06_disc_emission_compare.py  # 圆盘源：朗伯 vs NA=0.01，以及围挡（直射杂光）对比
│  ├─ 07_run_scene.py          # **通用场景运行器**：读 configs/*.yaml 跑所有组合
│  ├─ 08_optiland_compare.py   # 与 optiland 0.6.3 逐光线/照度对拍（三种口径）
│  ├─ 09_draw_optiland.py      # 用 optiland 的 draw() 画光路，再叠加光源/挡板/接收面
│  ├─ 10_lens_library.py       # 公开处方 → data/lenses/（格式转换 + 定光阑 + 双重校验）
│  ├─ 11_conoscope.py          # 锥光/Fourier 用法：角度→半径映射与正弦条件偏差
│  ├─ 12_import_lens.py        # 导入 Zemax .zmx / CODE V .seq → LensSystem/JSON，含导入自检
│  └─ 13_ct_spectrometer.py    # Czerny-Turner 光谱仪：离轴非顺序追迹 + 2856 K 焦面辐照度
├─ DOC/
│  ├─ infrastructure/README.md   # 工程结构：模块依赖、对象关系、运行时调用链（mermaid 图）
│  └─ results/                   # 实验结果与解读（README 第 6 章的拆分，逐个实验一个 md）
└─ results/  # 产物（按"哪个脚本产出"分目录，见下）
```

`results/` 里的每个子目录对应一个脚本，脚本的输出路径已经写死到对应子目录，重跑不会又散落回顶层：

| 目录 | 产出脚本 | 内容 |
|---|---|---|
| `point_source/` | `02_point_source.py` | 点光源几何/衍射 PSF 的图、csv、npz、summary |
| `area_source/` | `03_area_source.py` | 大面积朗伯源与圆盘源的地图、数据、summary |
| `disc_emission/` | `06_disc_emission_compare.py` | 朗伯 vs NA=0.01、围挡 ON/OFF 的图与直射杂光数据 |
| `optiland/` | `08_optiland_compare.py` | 与 optiland 的逐光线/照度对拍：表、JSON、四张对比图 |
| `layout/` | `04_draw_layout.py`、`09_draw_optiland.py` | 光路图（`fig_layout.png`、`draw_<场景>.png`） |
| `scenes/<场景名>/` | `07_run_scene.py` | 每个场景一套：`resolved_scene.yaml`、`run_*.npz`、`fig_*.png`、`summary.csv/md` |
| `import_selftest/` | `12_import_lens.py` | 往返导出的 `.zmx`/`.seq` 与场景接入用例；报告在 `import_selftest.md` |
| `ct_spectrometer/` | `13_ct_spectrometer.py` | C-T 光谱仪：光路图、焦面辐照度地图、谱线/色散/分辨率曲线、`ct_spectrum.csv`、`summary.md/json` |
| 顶层 | `01`、`05` | `validation_report.md`（校验逐项记录）、`report.md`（总报告，图片用相对链接指向各子目录） |

模块之间的依赖方向、对象关系、五条光路通道（共轴四条 + 离轴一条）的调用链，以及挡板的三条传参路径，见 [`DOC/infrastructure/README.md`](DOC/infrastructure/README.md)；各实验的数据与图见 [`DOC/results/`](DOC/results/)。

---

## 3. 环境与运行

```powershell
# 1) 建环境（Windows PowerShell，注意用 ; 而不是 &&）
conda env create -f environment.yml
# 或：conda create -n lenssim python=3.11 -y
#     conda run -n lenssim pip install -r requirements.txt

# 2) 依次跑
conda run -n lenssim python scripts/00_selftest.py            # 解析自检
conda run -n lenssim python scripts/00_make_spectra.py        # 生成示例 SPD（可选）
conda run -n lenssim python scripts/00_fetch_prescription.py  # 生成 data/*.json
conda run -n lenssim python scripts/01_validate_system.py     # 交叉校验（不通过会非零退出）
conda run -n lenssim python scripts/04_draw_layout.py         # 光路图
conda run -n lenssim python scripts/02_point_source.py --rays 4e6 --diffraction
conda run -n lenssim python scripts/03_area_source.py --rays 1.6e7
conda run -n lenssim python scripts/06_disc_emission_compare.py --rays 8e6   # 发光特性 + 围挡
conda run -n lenssim python scripts/07_run_scene.py --config configs/scene_disc_emission.yaml
conda run -n lenssim python scripts/12_import_lens.py --selftest   # 外部模型导入自检（Zemax/CODE V）
conda run -n lenssim python scripts/13_ct_spectrometer.py        # Czerny-Turner 光谱仪（2856 K 焦面照度）
conda run -n lenssim python scripts/05_make_report.py          # 汇总 results/report.md
```

常用参数：`--rays`（光线数）、
`--spectrum mono:550|fdc|planck:2856|file:data/spectra/xxx.csv`（光谱）、
`--bin-um/--bin-mm`（分箱）、`--diffraction`（开关衍射 PSF）、`--case A|B|AB`、
`--skip-small-aperture-check`（跳过 cos⁴ 极限对照算例）。

---

## 4. 物理模型与算法

### 4.1 镜头处方与工作点

处方来自开源样例 `optiland.samples.objectives.CookeTriplet`（MIT 许可，源自 Zemax 公开样例
"Cooke 40 degree field"），由 `scripts/00_fetch_prescription.py` 导出并校核：

| # | R (mm) | t (mm) | 玻璃 | 半口径 (mm) | 备注 |
|---:|---:|---:|---|---:|---|
| 0 | 22.01359 | 3.25896 | SK16 | 8.85 | L1 前 |
| 1 | −435.76044 | 6.00755 | air | 8.25 | L1 后 |
| 2 | −22.21328 | 0.99997 | F2 | 4.55 | L2 前 |
| 3 | 20.29192 | 4.75041 | air | 3.80 | **孔径光阑**（L2 后表面） |
| 4 | 79.68360 | 2.95208 | SK16 | 7.10 | L3 前 |
| 5 | −18.39533 | 42.20778 | air | 7.50 | L3 后（无限远共轭的 BFD） |
| 6 | ∞ | — | — | — | 像面 |

* 玻璃色散用 `opticalglass` 的 Schott 目录；`SK16` 在现行目录里对应 **N-SK16**（同成分，nd 一致），
  脚本会把解析到的 `目录/玻璃名` 写进验证报告。
* 各面"有效半口径"由**全视场光束落点 +0.5 mm 机械余量**给出（光阑除外），这样机械孔径不引入额外渐晕，
  渐晕只由光阑本身决定；这些数值已固化在 `data/cooke_triplet_f50.json`。
* 近轴量全部自算（y-ν 追迹）：EFL=50.0000、BFD=42.4151、FFL=−37.3459 mm，
  主面 z_P1=12.6541 / z_P2=10.3841 mm（相对首面顶点），与 optiland 的
  `f2()/F1()/P1()/P2()` 数值完全一致（见 `results/validation_report.md` §2/§6）。
* **300 mm 对焦**：先近轴预测 51.933 mm，再对真实光线做一维搜索，最小化轴向弥散斑 RMS →
  **51.690 mm**（前移 0.24 mm，典型球差表现）。

### 4.2 自研追迹内核（`tracer.py`）

* 状态：`pos(3)/dir(3)/n/opl/alive/blocked_at`，全部 numpy 向量化，按块（默认 200 万条）处理以控内存。
* 求交：球面解一元二次方程取最小正根，平面取 `(z−z₀)/d_z`；法线按入射方向定向。
* 折射：`D' = μD + (μcosθᵢ − cosθₜ)N̂`，判别式 <0 判全反射并计数。
* 每面与半口径比较，超出口径即"遮挡"并记录面号（用于渐晕统计）。
* 光程 `OPL += n·t` 一路累加，供衍射模块算波前。

### 4.3 光源抽样（`sources.py`）——本项目的关键技巧

如果对朗伯面光源做半球余弦抽样，穿过入瞳的命中率只有 (D/2d)² ≈ 3×10⁻⁴，蒙特卡洛完全不可用。
这里改成**在入瞳圆盘内按面积均匀取点**再反推方向：

```
dΩ = cosθ_p · dA_pupil / r²
点光源：      P_ray = I · dΩ
朗伯面光源：  P_ray = L · A_src · cosθ_s · dΩ        (L 单位 W/(m²·sr)，A_src 单位 m²)
```

命中率接近 1，且每条光线的权重就是它真实代表的功率。入瞳用近轴 y-ν 反解（
`r_ep = r_stop/|A₀|`，`d_ep = od + B₀/A₀`），采样盘再放大 3% 兜住真实光线的光瞳偏差，
放大出去的部分会被实际光阑裁掉（无偏，只是少量效率损失）。

分块抽样时面积元必须用**总光线数**归一（`n_total`），否则每块都会重复计入全部功率——
这个坑在开发时被"总功率 > 光源功率"的异常抓出来过。

**窄发散角光源**（`emission_na=0.01`）：抽样改为在"面积 × 立体角"空间里做——源面上按面积均匀取点、
方向在发光锥内按立体角均匀取，每条光线代表 `L·cosθ·A·Ω/N`（**只除一次 N**）。
这类光源不能再用"瞄准入瞳"的策略（它的光大多射向镜头外），所以：
成像分量用锥抽样（抽样域限制在能进镜头的中央圆区，域外光线物理上不可能进入光瞳）；
**直射分量**（绕过镜头直接打到像面）由 `straylight.py` 用解析式单独算，两者不重复计数。
镜头外围默认视为装了**不透明环形挡板**（内孔 = 前组通光口径），直射分量恒为 0；
把这个挡板去掉时才会出现直射杂光。

### 4.4 探测器与辐照度定标（`detector.py`）

光线按功率权重落进矩形分箱，`E = Σw / (Δx·Δy)`，再换算到 W/m²。
同时统计每箱光线数，给出泊松噪声 `1/√N`（图上标注）。
多色光时（SPD 有多个波长）额外累加**分波长通道**，`to_npz()` 会写出
`irradiance_486.1nm / _587.6nm / _656.3nm` 这样的独立辐照度图，可直接看色差造成的通道差异。

### 4.5 光谱（`spectrum.py`）

`Spectrum` 存 (波长, 权重) 表，权重归一后按权重抽波长，每条光线带着自己的 λ 穿过系统，
因此色散是"天生支持"的。预置：`mono:550`（默认/验证用）、`fdc`（F/d/C 三线）、
`planck:2856`（近似标准光源 A）、`file:xxx.csv`（任意 SPD 两列）。

### 4.6 衍射 PSF（`diffraction.py`，按需开启）

1. 在**孔径光阑平面**上取 N×N 笛卡尔网格；
2. 用"数值雅可比 + Newton"迭代修正发射方向，使每条光线精确穿过网格点（求交只比 x/y，球面 sag 不参与）；
3. 追迹到像面，取 OPL，扣掉最小二乘平面（piston + tilt）得 OPD；
4. 光瞳函数 `P = A·exp(−i2πOPD/λ)`，`PSF = |FFT2(P)|²`；网格按近轴关系映射到出瞳
   （`r_xp/r_stop`），像面采样 `Δx = λ·z_ref/(N·Δp)`；
5. 扫描像距取 **Strehl 最大**处作为"衍射最佳焦"，与几何最佳焦对比。

---

## 5. 验证（四层，`results/validation_report.md`）

| 层 | 内容 | 结果 |
|---|---|---|
| 解析自检 | 平面折射 Snell + 光程；单球面焦点 vs `n'R/(n'−n)`；理想圆孔 Airy（83.8% 圈入半径 vs 0.61λ/NA）；朗伯总功率 vs `L·A·π·sin²θ`；窄发散角源（NA=0.01/0.05）vs `πL·sin²(min(发光锥, 孔径角))` | **6/6 通过**：误差 0 / 1e−9 mm / −1.2% / 0.15% / +1.0% / +2.1% |
| 同引擎对拍 | 同一条物理光线（物点→入瞳→像面）在 7 个面上的交点，与 `rayoptics` 比较 | 最大偏差 **2.7e−10 µm** |
| 独立引擎（一阶量） | 与 `optiland` 的 EFL / F# / EPD 比较 | 49.9998 vs 50.0000、5.0000 vs 5.0000、10.0000 vs 10.0000 |
| 独立引擎（光线） | 无限远共轭、瞳孔 0~0.95 的 6 条光线，像面 y 与 `optiland` 比较 | 最大偏差 **0.074 µm** |
| 独立引擎（点列图） | 同一套六角极坐标（90 条）下的 RMS 半径 | 0°: 4.36/4.37，14°: 12.22/12.22，20°: 11.15/11.10 µm（optiland/自研，Δ≤0.05 µm） |
| 独立引擎（像高） | 20° 主光线像高 | \|18.1349\| vs \|18.1350\| mm（差 0.1 µm） |
| 物理判据 | EFL=50±0.5 mm；F/#=5±0.05；20° 像高 vs \|m\|·h | 均通过（像高 −0.77%） |
| 辐射度（轴上） | 轴上照度 vs `πL·sin²u′` | −2.6%（判据 ±3%；等效 NA′=0.0831 vs 近轴 0.0843） |
| 辐射度（cos⁴） | 小孔径极限（光阑 1/5）r=15 mm 处 RI vs `cos⁴θ` | 85.9% vs 85.5%，**+0.5%**（判据 ±5%） |

> 唯一"超判据"的一项是：全孔径下相对照度与 cos⁴ 相差 9 个百分点（15 mm 处 94.6% vs 85.5%）。
> 这不是实现误差——同一代码把光阑缩到 1/5 后精确复现 cos⁴（+0.5%，见上表）。
> cos⁴ 本身是**小孔径近似**，NA=0.1 时出瞳是大立体角，衰减自然更平缓。详见 [§6.4](DOC/results/imaging.md)。

---

## 6. 结果与解读

全部数据、表格与图已拆分到 [`DOC/results/`](DOC/results/)，README 只保留结论速览与用法：

| 小节 | 内容 | 文件 |
|---|---|---|
| 6.1–6.5 | 光路、点光源（几何 / 衍射）、大面积朗伯源、圆盘源、cos⁴ 小孔径极限 | [`DOC/results/imaging.md`](DOC/results/imaging.md) |
| 6.6–6.7 | 朗伯 vs 窄发散角、镜头外围挡、近场大光源、方位偶极 | [`DOC/results/emission-stray.md`](DOC/results/emission-stray.md) |
| 6.8 | 与 optiland 0.6.3 逐光线 / 照度对拍 | [`DOC/results/crossvalidation.md`](DOC/results/crossvalidation.md) |
| 6.9–6.11 | 虚焦切片（od=60 / od=5）、锥光（Fourier）角度映射 | [`DOC/results/defocus-conoscope.md`](DOC/results/defocus-conoscope.md) |
| 6.12 | Czerny-Turner 光谱仪：离轴 + 非顺序追迹 + 2856 K 焦面照度 | [`DOC/results/ct-spectrometer.md`](DOC/results/ct-spectrometer.md) |

"哪个脚本产出哪张图"的完整映射见 [`DOC/results/README.md`](DOC/results/README.md)。

---

## 7. 场景配置文件（自己改发光面 / 镜头 / 遮挡屏 / 接收体）

`configs/*.yaml` 用声明的方式描述一次仿真，`scripts/07_run_scene.py` 负责解析并运行；
`src/lenssim/scene.py` 是解析器，校验失败会直接报错（不会静默用错参数）。

```powershell
conda run -n lenssim python scripts/07_run_scene.py --config configs/scene_disc_emission.yaml
conda run -n lenssim python scripts/07_run_scene.py --config configs/scene_disc_emission.yaml --check   # 只解析
conda run -n lenssim python scripts/07_run_scene.py --config ... --rays 2e6 --no-figures
conda run -n lenssim python scripts/07_run_scene.py --config ... --set lens.scale=2 --set simulation.seed=7
# 大光线数务必并行（单线程约 0.55 Mrays/s，12 核建议 8~10 进程）：
conda run -n lenssim python scripts/07_run_scene.py --config configs/scene_near_field.yaml --workers 8
```

> 渲染速度：顺序追迹是**内存带宽受限**的（(N,3) float64 临时数组），numpy 内核单核约 0.53 Mrays/s。
> 两条加速路径都已内置：
> * **numba 内核**（`tracer_numba.py`，`simulation.engine: numba` 或 `--engine numba`，`auto` 时默认）：
>   逐光线标量寄存器、无临时数组，trace 单核 0.59 → **3.05 Mrays/s（5.2×）**，端到端 0.53 → **1.49 Mrays/s（2.8×）**；
>   与 numpy 版本逐条等价（alive/blocked 完全一致，alive 光线 max|Δhit| = 9.6e−14 mm）。
> * **多进程**（`--workers N`）：把总光线数拆给 N 个进程、各写各的功率图再求和（权重按总数归一，结果与单进程一致）。
> 12 核机器实测并行度约 6.9 核：numpy 内核 2×10⁹ 条/组要 31 分钟，numba + 8 进程只要 **约 5 分钟**。

坐标：mm / nm；第一个透镜面顶点在 z=0，光沿 +z；发光面一般 z=-物距，接收体一般 `z: auto`（= 镜头像面）。

### 7.1 顶层字段

| 字段 | 说明 |
|---|---|
| `name` | 场景名，决定输出目录 `results/scenes/<name>/` |
| `spectrum` | `mono:550` / `fdc` / `planck:2856` / `file:data/spectra/xxx.csv` |
| `lens` | 镜头（见 7.2） |
| `baffles` | 遮挡屏列表（见 7.3），可为空 |
| `sources` | 发光面列表（见 7.4） |
| `receivers` | 接收体列表（见 7.5） |
| `runs` | 组合列表（见 7.6）；省略时 = 所有 source × receiver |
| `simulation` | `rays` / `chunk` / `seed` / `direct_light` / `inflate` / `direct_samples` |

### 7.2 `lens`

| 键 | 说明 |
|---|---|
| `prescription` | 处方文件（相对配置文件）；例如 `../data/cooke_triplet_f50.json` |
| `surfaces` | 也可直接内联面表（高级用法）：`[{radius, thickness, glass, semi_aperture, is_stop}, ...]`，末面自动补像面 |
| `scale` | 整体缩放到另一个焦距（半径/厚度/口径/物距一起缩放） |
| `stop.diameter` | 光阑**物理直径**（mm）；`stop.epd` 则按无限远共轭 EPD 反解 |
| `focus.object_distance` | 物面到首面顶点（mm） |
| `focus.mode` | `none`(用处方原像距) / `paraxial` / `geometric_best` / `diffraction_best`(最大 Strehl) |
| `focus.image_distance` | 直接钉死像距，优先于 `mode` |

### 7.3 `baffles`（遮挡屏）

| 键 | 说明 |
|---|---|
| `type` | `annulus`（带孔挡板）/ `disc`（实心圆盘挡板）/ `tube`（镜筒、遮光罩） |
| `name` | 名字，会出现在 `summary.md` 的"被挡板挡"统计里 |
| `z` | annulus/disc 所在平面（mm，相对首面顶点，`auto` = 像面位置） |
| `r_inner` | 通光半径：`r < r_inner` 的光通过（`auto` = 前组通光口径） |
| `r_outer` | 板的外径，超出部分的光从板外绕过（缺省 ∞） |
| `z_start` / `z_end` | 仅 `tube` 用：圆柱内壁的轴向范围 |

语义：`annulus` 挡住 `r_inner < r < r_outer` 的光；`disc` 等价于 `r_inner=0`；
`tube` 挡住与半径 `r_inner` 的圆柱面相交的光。**所有挡板都是不透明、无反射**，
在顺序追迹里按"线段是否被截断"判定（`baffle.py`），关掉它们（`runs[].baffles: false`）
后这部分光才会被 `straylight.py` 当作直射杂光算到像面上。

### 7.4 `sources`（发光面）

| 键 | 说明 |
|---|---|
| `type` | `disc` / `rect` / `point` |
| `diameter` / `size` | 圆盘直径，或矩形的 `[宽, 高]`（mm） |
| `z` | 源面位置（mm，`auto` = -物距） |
| `radiance` | 辐亮度 L，W/(m²·sr)（`point` 用 `intensity`，W/sr） |
| `emission` | `lambertian`（全方向）/ `{na: 0.01}`（只在半角 asin(NA) 的锥内发光）/ `{pattern: 名, k: 值}` / `{expr: "1+0.9*cos(phi)"}`（任意 L(θ,φ)） |
| `domain_radius` | 抽样域半径（mm），`auto` 只在 `na` 模式下自动算；只为统计效率，域外光线物理上进不了镜头 |

`emission.pattern` 预设（`L(θ,φ) = radiance · f(θ,φ)`，θ 从源面法线起算、φ 由 +x 轴起算）：

| 名称 | f(θ,φ) | 说明 |
|---|---|---|
| `azimuth_dipole` | `1 + k·sinθ·cosφ` | 一侧亮一侧暗；总功率仍 = 朗伯（方位平均抵消） |
| `azimuth_quadrupole` | `1 + k·sin²θ·cos2φ` | 对角亮/暗 |
| `cosine_power` | `cos^k θ` | 旋转对称但非朗伯（如 LED 的窄配光） |
| `elliptical` | `1 + k·sin²θ·cos²φ` | 两个方位的权重不同 |
| `expr` | 任意表达式 | 变量 `theta`、`phi`（弧度）、`k`、`pi`，可用 `sin/cos/exp/sqrt/...` |

> 注意：任何**物理上合理**的角向分布在 θ→0 处都必须回到常值（正前方没有"方位"可言），
> 所以近场正对镜头时，偶极型分布只能带来 ±(k·sinθ) 量级的差异；`expr` 可以写非物理的
> `1+0.9*cos(phi)` 来放大效应，仅用于验证引擎。

### 7.5 `receivers`（接收体）

| 键 | 说明 |
|---|---|
| `z` | `auto` = 镜头像面；给数值则该次运行把像面挪到那个 z（等价于改后截距） |
| `size` | `[宽, 高]`（mm），以光轴为中心；或 `half_width` 表示 ±r 的方窗 |
| `center` | `[cx, cy]`，缺省 `[0, 0]` |
| `bin` | 分箱尺寸（mm），决定像元大小与统计噪声 |

### 7.6 `runs`（组合）

```yaml
runs:
  - {source: disc_lambertian, receiver: full_frame, label: lambert_baffled}
  - {source: disc_lambertian, receiver: full_frame, baffles: false, label: lambert_no_baffle}
```

`baffles: false` 表示这一次**去掉遮挡屏**（对比直射杂光用）；`label` 决定图/数据文件名。

### 7.7 产物

`results/scenes/<name>/` 下：`resolved_scene.yaml`（含 `auto` 的实际取值，便于复现）、
`summary.csv` / `summary.md`（每次运行的中心照度、峰值、功率、直射/成像比、被挡板拦截比例）、
`run_<label>.npz`（成像与直射两套辐照度图）、`fig_<label>.png`、`fig_overview.png`。

> 注意：YAML 1.1 会把 `1.0e6` 读成字符串，`scene.py` 已做兼容，但配置里写 `6000000` 更稳。

### 7.8 三个现成示例

* `configs/scene_disc_emission.yaml`：同一个 Ø150 mm 圆盘分别用朗伯与 NA=0.01 发光，
  并各跑一次"遮挡屏 ON / OFF"，复现 [§6.6](DOC/results/emission-stray.md) 的对比（实测：朗伯 直射/成像 = 5.61×，
  窄角度 8.12×；遮挡屏 ON 时直射恒为 0）。
* `configs/scene_illumination.yaml`：260×200 mm 大面积朗伯源 + 环形挡板 + 镜筒遮光罩，
  输出 135 全画幅照度图（中心 2.181e−2 W/m²，与 [§6.4](DOC/results/imaging.md) 一致；镜筒额外拦掉 5764 条视场外杂光）。
* `configs/scene_near_field.yaml`：**近场大光源**（Ø400 圆盘距前顶点 60 mm + Ø600 挡板，
  两者都远大于 36×24 像面），比较朗伯 / NA=0.01 / 方位偶极三种发光条件，见 [§6.7](DOC/results/emission-stray.md)。
* `configs/scene_defocus.yaml`：**虚焦切片**（物在 −60、镜头不重对焦、接收面仍在
  z=69.66 = 300 mm 物距的像面），圆盘 Ø60、挡板外径 25 mm，见 [§6.9](DOC/results/defocus-conoscope.md)。

### 7.9 光路可视化：默认交给 optiland（`09_draw_optiland.py`）

```powershell
conda run -n lenssim python scripts/09_draw_optiland.py --config configs/scene_defocus.yaml
conda run -n lenssim python scripts/09_draw_optiland.py --config configs/scene_near_field.yaml --num-rays 7
# 想让光路图直接落在场景文件夹里（和 run_*.npz / summary.md 放一起）：
conda run -n lenssim python scripts/09_draw_optiland.py --config configs/scene_defocus.yaml `
    --out scenes/defocus_slice_z69/layout_rays
# 放大检查镜片画法（只看 z∈[0,22]、纵轴 ±11）：
conda run -n lenssim python scripts/09_draw_optiland.py --config configs/scene_defocus2.yaml `
    --zoom 0,22 --out layout/lens_zoom_cooke
```

**三个必须知道的坑**（都踩过）：

1. `draw()` 要求**有限物距**——物面厚度不能是 `inf`，否则报 "Object surface is at infinity"；
2. **必须先设光瞳**——`set_aperture('EPD', 10)`，否则报 "No aperture is defined"；
3. **每面机械口径必须写进 `surface.aperture`**——`add(..., semi_aperture=8.85)` 会被 optiland
   **静默忽略**，光设 `s.semi_aperture` 属性也不影响画图（画图/信息面板读的是
   `surface.aperture.r_max`）。正确写法：

   ```python
   from optiland.physical_apertures import RadialAperture
   s.aperture = RadialAperture(r_max=8.85)
   s.semi_aperture = 8.85        # 两处都设，图与信息一致
   ```

   漏了这一条，`draw()` 会把镜片画成**没有口径约束的大块**（看着像换了颗镜头）；
   放大核对：`results/layout/lens_zoom_cooke.png`（前组 8.85→8.25、中间双凹 4.55→3.80、后组 7.10→7.50）。

> 顺带一句：**这个口径只影响画图，不影响仿真**——optiland 的 `Optic.surfaces.trace(rays)`
> 即使设了 `RadialAperture` 也不裁机械口径（实测 alive 恒 100%），所以 [§6.8](DOC/results/crossvalidation.md) 的结论（自研裁、
> optiland 不裁，差 11%）不受影响。

分工与理由：

| 元素 | 谁画 | 原因 |
|---|---|---|
| 镜头剖面、光瞳光线、机械口径、3D 视图 | **optiland `Optic.draw()`** | 成熟、口径/视场/渐晕都处理好了，不必自己维护 |
| 面光源盘、环形挡板/镜筒、接收面位置、虚焦标注 | matplotlib 叠加 | optiland 的**序列**模型表达不了这些非序列元素 |

两个必须知道的坑：`draw()` 要求**有限物距**（物面厚度不能是 `inf`，否则报
"Object surface is at infinity"）和**已设置光瞳**（`set_aperture('EPD', 10)`，否则报
"No aperture is defined"）。脚本里会把接收面 z 换算成 optiland 的末面厚度，
并用主光线实测"切片放大率"来决定画几个视场。

### 7.10 镜头库 `data/lenses/`（`10_lens_library.py`）

```powershell
conda run -n lenssim python scripts/10_lens_library.py                 # 全部导出 + 校验
conda run -n lenssim python scripts/11_conoscope.py --lens wide_angle_100fov   # 锥光用法验证
```

| 名称 | 面数 | f (mm) | EPD (mm) | 视场 | ΔEFL vs optiland | 逐光线 max\|Δ\| |
|---|---|---|---|---|---|---|
| `wide_angle_100fov` | 19 | 0.6560 | 0.164 | ±50° | 0.049% | 0.084 µm |
| `wide_angle_170fov` | 17 | 0.2049 | 0.114 | ±85° | 0.051% | 0.038 µm |
| `petzval_f14` | 9 | 50.541 | 36.13 | ±7° | 0.085% | 0.37 µm |
| `double_gauss` | 11 | 99.982 | 20.00 | ±14° | 0.022% | 0.15 µm |
| `projection_120fov` | 24 | 1.1229 | 0.401 | ±60° | 0.041% | 0.022 µm |

* **来源**：处方数值取自 optiland 0.6.3 的公开示例 `samples.objectives`（docstring 里带上游出处，
  例如 `ObjectiveUS008879901` 基于美国专利 8,879,901）。本项目**只做格式转换、定光阑与校验**，
  不改动光学参数，也不主张处方本身的权利；再分发请同时注明 optiland。
* **口径约定**：原处方**没有机械口径**，所以库里的镜头一律不渐晕（`semi_aperture=1e6`），
  只把**光阑按参考 EPD 反解**（`0.5·EPD·|y_stop|`）。这与"会不会照度偏高"直接相关（见 [§6.8](DOC/results/crossvalidation.md)）。
* **关于锥光镜头**：网上**没有**公开的 conoscopic 镜头处方（只有 Zemax 知识库的 "conoscopic sensor"
  示例、Thorlabs 的 f-theta 目录镜头、以及专利）。可用做法是拿广角/鱼眼处方当前焦面锥光镜，
  实测见 [§6.10](DOC/results/defocus-conoscope.md)：`wide_angle_100fov` 在 34° 内满足正弦条件到 ±2%。
* **已知限制**：`ffl()`（前焦点）对 f<1 mm 的微型镜头仍不稳定（前焦点几乎贴在首面顶点，
  近轴求根退化），会返回 `nan`；这不影响视场/照度/逐光线计算，只影响"把物面放到前焦面"的用法——
  [§6.10](DOC/results/defocus-conoscope.md) 因此改用**平行光束**测同一张角度映射（两者等价）。

### 7.11 从 Zemax / CODE V 导入镜头（`lenssim.fileio`、`scripts/12_import_lens.py`）

`lens` 段的 `prescription` 不再只认本仓库的 JSON：`.zmx`（Zemax 顺序模式）与 `.seq`（CODE V）
会按后缀自动分派到 `src/lenssim/fileio/`，转换后得到同一个 `LensSystem`，后续追迹/照度/场景
代码一行都不用改。解析器是自研的纯 numpy 实现，**不依赖 optiland 或 ZOS-API**。

```powershell
# 导入并打印面表 + 近轴量（给了 --compare 就会逐面比对本仓库 JSON）
conda run -n lenssim python scripts/12_import_lens.py data/import/cooke_triplet.zmx --compare data/cooke_triplet_f50.json

# 转成本仓库 JSON，之后就能在 configs/*.yaml 里直接用
conda run -n lenssim python scripts/12_import_lens.py my_lens.zmx --out data/lenses/my_lens.json

# 反向导出，拿回 OpticStudio / CODE V 复核
python -c "import sys; sys.path.insert(0,'src'); from lenssim import LensSystem; LensSystem.from_file('m.zmx').save('m.seq')"

# 自检：往返一致性 / 单位换算 / 光阑规则 / 不支持面型 / 场景接入
conda run -n lenssim python scripts/12_import_lens.py --selftest
```

场景文件里这样写（`import` 段可选）：

```yaml
lens:
  prescription: ../data/import/cooke_triplet.zmx   # 相对场景文件或仓库根目录
  stop: {epd: 10}                                  # 可选：覆盖文件里的光阑口径
  import: {strict: false, glass_map: {SK16_OHARA: N-SK16}}
  focus: {mode: geometric_best, object_distance: 300}
```

**已支持的关键字**（覆盖"镜头数据编辑器"级别的常规球面系统）：

| 文件 | 解析的内容 |
|---|---|
| `.zmx` | `VERS/MODE/NAME/UNIT/ENPD/WAVM`、`SURF n`、`TYPE STANDARD`、`CURV`、`DISZ`、`GLAS`（含 `SCHOTT SK16` 目录前缀）、`DIAM/FLAP`、`STOP`（可写在 `SURF` 行）、`COMM`、`!` 注释行 |
| `.seq` | `LEN/DIM/WL/TITLE/EPD/REF`、`SO n`/`S n`、`RDY/RAD`、`CUY`、`THI`、`GLA`、`SDY/APY/AP`、`STO`、`S1..S7` 区间、"一列数值对应连续面"的简写 |

**转换规则**（也是导入后数字是否对得上的前提）：

* **面 0 是物面**：只把它的 `DISZ`（`.seq` 里是 `SO 0 0` 后的 `THI`）当物距，像面永远是最后一个面。
* **单位自动换算成 mm**：`UNIT MM/CM/M/INCH`、`DIM MM/IN`；`WAVM`/`WL` 统一换成 nm。
* **光阑**：优先文件里的 `STOP`；没有就取**最小口径面**；只有 `ENPD/EPD` 而光阑无口径时用
  `0.5·EPD·|y_stop|` 反解。用了哪条规则会写进 `system.meta["import"]["stop_rule"]`。
* **玻璃**：走 `opticalglass` 目录，`SK16`／`N-SK16` 互认，`SCHOTT SK16` 自动挑能解析的那一段；
  查不到的用 `--glass-map 源名=目标名` 显式映射，否则直接报错（不会悄悄当空气算）。
* **不支持就报错**：非球面（`CONI≠0`、`PARM`、`EVENASPH`、`ASP`）、坐标断点/倾斜偏心
  （`TYPE COORDBRK`、`YDE/XDE/ADE`）、柱面/环曲面、反射镜（`MIRROR`/`REFL`）、`MODE NONSEQ`。
  确需近似时加 `--approximate`（YAML 里 `import: {strict: false}`），近似项会逐条记在
  `system.meta["import"]["approximations"]`——报告里能查到哪些数不是"原样"算出来的。
* `.len` 是 CODE V 的**二进制**镜头文件：导入时会给出明确提示，请先在 CODE V 里导出 `.seq`。

自检（`results/import_selftest.md`）覆盖：JSON→`.zmx`→读回 逐面 max|Δ| = 2.3e−10 mm、ΔEFL = 3.3e−11%；
JSON→`.seq` 逐面 2.0e−12 mm、ΔEFL = 0；`SCHOTT SK16`、`STOP` 写在 `SURF` 行、只有 ENPD、
`UNIT INCH`、`S1..S2` 区间赋值这些写法都能正确还原；非球面/坐标断点/二进制 `.len` 能被识别并拒绝。

---

## 8. 单位与约定

* 长度 mm，波长 nm，波长对外接口与 `opticalglass.calc_rindex` 一致（nm）。
* 光度/辐射度量用 SI：辐亮度 L W/(m²·sr)，强度 I W/sr，辐照度 W/m²。
  面光源的发光面积在 `sources.py` 内部换算成 m²（几何仍用 mm），避免 10⁶ 量级的单位错。
* 坐标：z 为光轴，首面顶点 z=0，物面 z=−300；`Surface.thickness` 是"到下一面的距离"，
  因此**像距存放在最后一个镜面的 thickness 上**。
* 离轴模块（`optics3d` / `spectrometer`）另用一套约定：光栅顶点在原点、法线 +z，
  长度 mm、角度 **rad**（对外参数给 deg）；光栅波长内部用 **µm**（`mλ/d` 的量纲需要）
  并与 `Element.grating_period_um` 配对。

---

## 9. 局限与后续

1. **无镀膜/吸收**：默认 100% 透过（可在 `tracer` 里给每面乘 Fresnel/透过率系数）。
2. **单色为主**：多光谱能力已具备（SPD + 逐光线色散），但报告中的照度数字都是 550 nm 单色。
3. **衍射 PSF 用近轴映射**：光阑网格 → 出瞳、平面参考波前，NA≈0.08 下误差 <1%。
4. **机械孔径是"光束落点+0.5 mm"反推的**（处方本身不含机械图），因此渐晕只来自光阑与 20° 以外的视场。
5. **围挡/杂光**：默认按"镜头外围有不透明环形挡板"处理（直射光被完全遮挡），挡板与光线反射、
   镜筒内壁散射都没有建模；去掉挡板的对比见 [§6.6](DOC/results/emission-stray.md)。
6. **像面视为理想平面探测器**，未计像素填充、微透镜、量子效率、散射杂光。
7. 正向蒙特卡洛的统计噪声与光线数成反比：单像元噪声 = 1/√N_bin，报告里所有曲线都标了归一化方式。
8. **外部模型导入只覆盖球面/平面共轴系统**：非球面、倾斜/偏心、柱面与反射镜会明确报错
   （确需近似时 `--approximate`，近似项会记进 `meta`）；CODE V 只认文本 `.seq`，二进制 `.len` 需先导出。
9. **`optics3d` 的元件面型只有球面/平面 + 平面反射光栅**：非球面离轴镜、柱面、任意面型的
   通用求交还没做；C-T 的像散与彗差也没做优化校正（[§6.12](DOC/results/ct-spectrometer.md) 的 2.38 nm 就是它）。
   光栅效率、镀膜反射率都按常数建模，没有带级次/波长/偏振的效率曲线。
10. **没有表面散射**：`optics3d` 只有镜面/光栅/吸收三种交互，镜面粗糙度与内壁 BRDF 一律按 0 处理，
    所以它算不出真正的散射杂光（只能算几何鬼像）。这块 optiland 的 NSQ 有 Harvey-Shack/查表
    BRDF，但 0.6.3 的 NSQ 还没有光栅组件、且是预发布 API，两边的能力是互补而非重叠的。
   也没有优化器（设计阶段请用 optiland/Zemax）。

后续可加：真实镀膜/光栅效率曲线（随波长与级次）、多光谱/白光合成、MTF 与相对照度联合评估、
探测器 MTF（像素积分）与噪声模型、离轴非球面与自由曲面的求交。
（Zemax `.zmx` / CODE V `.seq` 导入已支持，见 §7.11；离轴非顺序追迹已支持，见 [§6.12](DOC/results/ct-spectrometer.md)。）

---

## 10. 关键参数速查

| 参数 | 值 |
|---|---|
| 物距 / 像距（合焦） | 300 mm / 51.690 mm |
| 放大率 / 物方半视场（135FF） | −0.1904 / 20.75° |
| EFL / F#(∞) / EPD | 50.0000 mm / 5.0000 / 10.0 mm |
| BFD / FFL / 主面 z_P1、z_P2 | 42.4151 / −37.3459 mm / 12.6541、10.3841 mm |
| 入瞳（300 mm 共轭） | z=+11.51 mm, r=5.00 mm |
| 出瞳 / z_ref | z=+9.22 mm, r=5.117 mm / 60.14 mm |
| 像方 NA′（近轴 / 实测等效） | 0.0843 / 0.0831 |
| Airy 首暗环半径 | 3.98 µm |
| 轴上照度（L=1） | 2.17e−2 W/m²（理论 2.23e−2） |
| 相对照度（全视场） | 84.0%（cos⁴=73.0%，cos²=85.4%） |