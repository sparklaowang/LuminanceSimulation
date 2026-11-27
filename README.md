# 相机镜头像面照度仿真：自研光线追迹器 + 开源件校验

用 Python 从零实现一个**顺序光线追迹内核**，再用它仿真一颗公开的通用镜头
（Cooke 三片式，f≈50 mm、NA=0.1、覆盖 135 幅面）在 **300 mm 工作距**下对
**点光源（合焦）** 与 **朗伯面光源** 成像时的像面照度分布。

处方、玻璃色散、近轴量与交叉校验全部复用开源件（`opticalglass` / `rayoptics` / `optiland`），
只有"任意方向、任意权重、上千万条光线的蒙特卡洛辐照度引擎"是自研的——这正是现成库给不了的能力。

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
| 发光特性对比（§6.6） | 同一圆盘改成 NA=0.01 窄发散角后：中心照度 0.41×、成像总功率 **1/519**、光斑从 Ø28 mm 缩到 Ø~1.5 mm；**去掉围挡时直射光功率分别是成像光的 5.6×（朗伯）/ 8.0×（窄角）**，装环形挡板后直射分量恒为 0 |
| 校验 | 解析自检 6/6；与 rayoptics 逐光线 7 个面交点偏差 **2.7e−10 µm**；与 optiland 的 EFL/F#/EPD/主面/点列图一致（点列图 Δ≤0.05 µm） |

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
│  └─ diffraction.py # 光阑网格瞄准 → OPD → 光瞳函数 FFT → 衍射 PSF/Strehl（按需）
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
│  └─ 11_conoscope.py          # 锥光/Fourier 用法：角度→半径映射与正弦条件偏差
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
| 顶层 | `01`、`05` | `validation_report.md`（校验逐项记录）、`report.md`（总报告，图片用相对链接指向各子目录） |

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
> cos⁴ 本身是**小孔径近似**，NA=0.1 时出瞳是大立体角，衰减自然更平缓。详见 §6.4。

---

## 6. 结果与解读

### 6.1 光路（`results/layout/fig_layout.png`）

![光路](results/layout/fig_layout.png)

全视场光扇 + 镜头局部放大；可见光阑位于负片后表面，三片均为球面。

### 6.2 点光源（合焦，`results/point_source/point_source_geom.png` + `.csv` / `point_source_profile.csv`）

* 抽样 2×10⁶ 条，91.6% 到达像面；投向入瞳的功率 8.585e−4 W（I=1 W/sr），其中 91.6% 落在 ±20 µm 视窗内。
* **几何弥散斑**：RMS 4.48 µm、最大 8.40 µm；峰值照度 4.37e7 W/m²。
* Airy 半径（3.98 µm）内只圈入 **45.3%**（理想为 83.8%），说明弥散斑已大于衍射斑——
  这是"把无限远设计拿到 0.19× 用"的必然结果（球差未校正）。

![点光源](results/point_source/point_source_geom.png)

### 6.3 点光源（衍射，`--diffraction`，`results/point_source/point_source_diffraction.png`）

* 出瞳 z=9.22 mm、半径 5.117 mm，z_ref=60.14 mm → 反推 Airy 半径 3.95 µm（与解析 3.98 µm 一致）。
* Strehl 扫描发现**衍射最佳焦比几何最佳焦前移 0.30 mm**（51.39 mm），此处 Strehl=**0.351**、RMS 波像差 **0.176 λ**。

![衍射](results/point_source/point_source_diffraction.png)

> 解读：几何 RMS 最小（把光线"能量重心"压最紧）与 Strehl 最大（把波前压最平）不是同一个面，
> 这在三阶球差主导时很典型。做大光圈成像评估时，应以 Strehl/MTF 最佳焦为准。

### 6.4 大面积朗伯源（`results/area_source/area_source_large_map.png`）

源 260×200 mm 充满画幅，L=1 W/(m²·sr)，探测器 = 36×24 mm，0.25 mm 分箱，1.6×10⁷ 条光线。

| 量 | 实测 | 参考 |
|---|---|---|
| 轴上辐照度 | **2.1715e−2 W/m²** | πL·sin²u′ = 2.2328e−2（近轴），**97.3%** |
| 等效像方 NA′ | 0.0831 | 近轴 0.0843（差异来自真实光瞳边缘/像差） |
| 0.7 视场（15.1 mm）相对照度 | **93.5%** | cos⁴=84.8%，cos²=92.1% |
| 全视场（21.3 mm）相对照度 | **84.0%** | cos⁴=73.0%，cos²=85.4% |
| 画幅内 min/max | 79.8% | 角部受轻微渐晕（±20° 设计视场外） |
| 小孔径对照（光阑 1/5，NA′=0.017） | **74.7%** | cos⁴=75.4% —— 小孔径极限被复现 |

![大面积源](results/area_source/area_source_large_map.png)

> 解读：**cos⁴ 是小孔径近似**。把光阑缩到 1/5 后，实测相对照度几乎精确落在 cos⁴ 曲线上（74.7% vs 75.4%）；
> 而全孔径（NA′=0.084）时出瞳是大立体角，照度衰减明显更缓，落在 cos² 与 cos⁴ 之间。
> 所以"相对照度 = cos⁴"对这条 f/5 的镜头在 20° 画幅角上会**低估约 11 个百分点**。

### 6.5 圆盘朗伯源（`results/area_source/area_source_disc_map.png`）

源 Ø150 mm，0.19× 缩小成像：

* 像盘内平均照度 **2.144e−2 W/m²**（近轴理论 96.0%）。
* 像盘 50% 半径 **14.207 mm**，理论 |m|·R_src = **14.277 mm**（−0.5%）。
* 盘内照度平坦（边缘处略暗，符合相对照度趋势），边缘过渡在 0.05 mm 分箱 + 环平均尺度内完成。

![圆盘源](results/area_source/area_source_disc_map.png)

### 6.6 圆盘源的发光特性：朗伯 vs NA=0.01，以及镜头外的围挡

`scripts/06_disc_emission_compare.py` 用同一个 Ø150 mm 圆盘（L=1 W/(m²·sr)，300 mm 处），
把发光特性换成"只在半角 asin(0.01)=0.573° 的锥内发光"，并显式比较**装/不装围挡**两种情况。
围挡模型：镜头外围的不透明环形挡板，内孔 = 前组通光口径 8.85 mm。

| 条件 | 成像分量 | 直射杂光（无围挡） | 直射/成像功率 |
|---|---|---|---|
| 朗伯（全方向） | 中心 2.187e−2 W/m²，总功率 1.245e−5 W，像盘 R50 10.11 mm | 中心 3.46e−2、画幅均值 8.09e−2 W/m²，总功率 6.99e−5 W | **5.6×** |
| 窄发散角 NA=0.01 | 中心 8.86e−3 W/m²（0.41×），总功率 2.40e−8 W（1/519），光斑 R50 706 µm / R80 1010 µm | 中心 **0**（落在镜头阴影里）、均值 2.22e−4 W/m²，总功率 1.92e−7 W | **8.0×** |

* **发光特性差异**：窄角度下只有中央 ±8.3 mm 的源区能进镜头，像从 Ø28 mm 的圆盘缩成
  Ø~1.5 mm 的亮斑；中心照度只降到 0.41×（因为像变小、能量更集中），但**成像总功率只有 1/519**。
  换句话说，"光更集中"不等于"像面更亮"，要看有多少光真正进了光瞳。
* **围挡的作用**：环形挡板把直射分量彻底清零（直射功率 = 0）。去掉挡板时直射光功率是成像光的
  5.6×（朗伯）/ 8.0×（窄角度），像会被完全淹没。
* **可验证的几何特征**：窄角度源的像面中心落在**镜头自身的阴影**里（半径 ≈8.9 mm 内没有直射光），
  只有周边被直射光覆盖——这正是 `straylight.py` 里"线段是否穿过镜头通光孔径"的判据结果。

![发光特性对比](results/disc_emission/disc_emission_image.png)

![围挡作用](results/disc_emission/disc_emission_baffle.png)

![围挡示意](results/disc_emission/disc_emission_baffle_layout.png)

### 6.7 近场大光源：朗伯 / NA=0.01 / 方位不对称（`configs/scene_near_field.yaml`）

将圆盘和遮挡屏都放大到远大于像面，并把光源贴到镜头前 **60 mm**（m = −2.21，像距 152.8 mm，
像面在 z=170.7 mm）：Ø400 圆盘 + Ø600 环形挡板（内孔 = 前组 8.85 mm），接收体仍是 36×24。

**高精度版本**：每组 **2×10⁹ 条光线**（先前的 100 倍），像元 **0.05 mm（720×480）**，
8 进程 + numba 内核，4 组共约 20 分钟。每像元 ~1500 条、统计噪声 2.6%（NA=0.01 组 ~9200 条 / 1.0%）。

| 发光条件 | 成像中心 W/m² | 成像峰值 W/m² | 成像功率 W | 左右不对称 | 直射杂光 |
|---|---|---|---|---|---|
| (1) 朗伯 | **3.031e−3**（理论 πL·sin²u′ = 3.14e−3） | 3.152e−3 | **2.6051e−6** | −0.0% | 0 |
| (2) NA=0.01（半角 0.573°） | **6.446e−5**（理论 6.45e−5） | 6.525e−5 | **2.3963e−8**（1/109） | −0.0% | 0 |
| (3) 偶极 `1+sinθcosφ`（物理） | 3.035e−3 | 3.434e−3 | **2.6051e−6**（与朗伯相同） | **+11.3%** | 0 |
| (4) 偶极 `1+0.9cosφ`（非物理，放效应） | 3.032e−3 | 5.723e−3 | 2.6051e−6 | **+106.5%** | 0 |

* **朗伯**：像面（36×24 = 源面 16×11 mm 的像）照度均匀，中心值与 `πL·sin²u′` 一致（u′ 由入瞳
  半径 5 mm / 71.5 mm 与 m 决定），挡板把直射光清零。
* **NA=0.01**：只有能被光阑接住的中央小区域（|r| 几毫米）成像，像面出现一个 **Ø≈22 mm 的亮斑**
  （图 2 里的圆盘），斑外全暗；中心照度降到朗伯的 1/47，成像总功率降到 1/109。
* **方位偶极（物理）**：总功率与朗伯**完全相同**（2.604e−6 W，方位平均恰好抵消），中心值也一样，
  但出现 **+11.2%** 的左右不对称 —— 这正是"非旋转对称发光"的可测特征。幅度之所以只有十几个百分点，
  是因为光源正对镜头，射向镜头的光 θ 只有 5°~7°（sinθ≈0.1），任何物理上合理的分布都必须随 θ→0
  收敛到常值。
* **理想化偶极**：用 `expr: "1 + 0.9*cos(phi)"`（φ 依赖不随 θ 收敛，非物理）把效应放大到 +106%，
  证明引擎可以处理任意 L(θ,φ)；总功率依旧守恒。

![近场总览](results/scenes/near_field_big_source/fig_overview.png)

![偶极（物理）](results/scenes/near_field_big_source/fig_3_dipole.png)

![偶极（理想化）](results/scenes/near_field_big_source/fig_4_dipole_ideal.png)

### 6.8 自研引擎 vs optiland 0.6.3：近场四光源对拍（`scripts/08_optiland_compare.py`）

同一批抽样光线分别送进自研 numba 内核与 optiland（`RealRays` + `Optic.surfaces.trace`），
几何用自研处方逐面重建（含机械半口径与光阑），像距/像面位置完全一致。

| 光源 | 自研 alive | optiland alive | 共同 alive | 像面落点 max｜Δ｜ | rms | E中心（自研） | E中心（optiland，同口径） | E中心（optiland 自身口径） |
|---|---|---|---|---|---|---|---|---|
| 1 朗伯 | 92.5% | 100% | 92.5% | 0.16 µm | 0.10 µm | 3.0410e−3 | **3.0410e−3** | 3.3756e−3（**+11.0%**） |
| 2 NA=0.01 | 71.1% | 100% | 71.1% | 0.15 µm | 0.10 µm | 6.3571e−5 | 6.3595e−5 | 6.3595e−5（+0.04%） |
| 3 偶极（物理） | 92.5% | 100% | 92.5% | 0.16 µm | 0.10 µm | 3.0445e−3 | **3.0445e−3** | 3.3796e−3（+11.0%） |
| 4 偶极（理想化） | 92.5% | 100% | 92.5% | 0.16 µm | 0.10 µm | 3.0976e−3 | **3.0976e−3** | 3.4378e−3（+11.0%） |

三点结论：

1. **追迹本身等价**：像面落点最大偏差 0.16 µm（近场大角度 + optiland 用 Hikari 目录的 F2/SK16，
   Δn≈1e−6）；在"同一批光线 + 同一个口径判据"下，像面照度**四位有效数字完全相同**。
2. **差别在"谁负责裁光"**：把光线束直接交给 `Optic.surfaces.trace` 时 optiland **不裁机械口径**
   （alive 恒为 100%），于是照度高 11%（窄角度源因为光束本来就细，只差 0.04%）。
   要用 optiland 的渐晕，必须走它的"视场 + 光瞳"高层 API（渐晕因子是每视场一次近似），
   而我们的口径判据是逐光线、逐面的。
3. **optiland 的杀手级缺口在"场景"**：0.6.3 已有 `nonsequential`（`ExtendedSource` /
   `IrradianceDetector` / `AnnularPlaneGeometry` / BSDF / ghost），但
   `sequential_to_nonsequential` 在这个 Cooke 三片式上直接失败
   （`NonWatertightVolumeError`：薄弯月面拼不出水密实体）；光源的角分布只支持
   "孔径形状 + 半角锥"，无法表达 `L(θ,φ)=1+sinθcosφ` 这种方位依赖。

图：`results/optiland/optiland_compare_layout_optiland.png`（optiland 自己的 `draw()` 光线图）、
`results/optiland/optiland_compare_layout_ours.png`（我们的 Ø400 盘 + Ø600 挡板布局）、
`results/optiland/optiland_compare_maps.png`（三种口径下的照度图）、`optiland_compare_profile.png`。

### 6.9 虚焦切片：物在 z=−60，接收器仍放在 300 mm 物距的像面（z=69.66）

镜头**不重新对焦**（仍按 300 mm 物距合焦，像距 51.6898 mm），光源在 z=−60：
od=60 的共轭像面其实在 **z=170.74**，所以 z=69.66 的探测器切在会聚光束中途，
等效放大率只有 **−0.826**（不是合焦时的 −2.207）。圆盘取 Ø60（覆盖 ±21.8 mm 视野），
挡板外径只需 25 mm。

| 光源 | E中心 W/m² | 峰值 W/m² | 成像功率 W | 左右不对称 | 有光像元 | 直射（均值/功率） |
|---|---|---|---|---|---|---|
| (1) 朗伯 | 2.179e−2 | 2.257e−2 | 1.7891e−5 | −0.0% | 100% | 2.23e−5 / 1.93e−8 W |
| (2) NA=0.01 | 4.928e−3 | 8.804e−3 | 2.3976e−8（1/746） | −0.0% | **0.9%** | 0 |
| (3) 偶极 `1+sinθcosφ` | 2.181e−2 | 2.642e−2 | 1.7892e−5 | **+29.1%** | 100% | 2.23e−5 / 1.93e−8 W |
| (4) 偶极 `1+0.9cosφ`（非物理） | 2.183e−2 | 4.244e−2 | 1.7892e−5 | **+131.5%** | 100% | 2.23e−5 / 1.93e−8 W |

* **虚焦不改变"能进多少光"，只改变"光落在哪"**：朗伯的中心照度 2.18e−2 与合焦工况同量级，
  但光斑从"Ø22 mm 的像"变成铺满全画幅的弥散斑。
* **NA=0.01 变成一个小亮点**（Ø≈2.5 mm，只占 0.9% 像元）：窄锥近似平行光，会聚在
  z≈60.2（后焦面），而探测器在 69.66（过了 9.5 mm）→ 一个刚过焦的小弥散斑；总功率只剩 1/746。
* **偶极的不对称被"放大"**：切片把视野从 ±8 mm 扩到 ±22 mm，射向镜头的光 θ 更大
  （sinθ 到 0.34），左右不对称从合焦时的 +11.3% 涨到 **+29.1%**；理想化偶极到 +131.5%。
  第 (4) 行中心那个暗斑正是 `1+0.9cosφ` 在 θ→0 不收敛的产物——反证了真实光源必须随 θ 收敛。
* **挡板外径的定量规则**：直射光在 z=0 的落点 \(r_0 = 0.537 h + 0.463 y\)，
  取 h_max=30、y_max=18 → 需 \(r_{out} \ge 24.5\) mm。本例用 25 mm 正好卡在边界，
  于是角上擦边的源点仍漏进 **0.1%** 的直射（2.2e−5 W/m²）；加到 30 mm 可归零。

![虚焦切片总览](results/scenes/defocus_slice_z69/fig_overview.png)

**光路图**（optiland `draw()` 画镜头与光线，我们叠加 Ø60 光源盘、Ø25 挡板与接收面）：
在接收面 z=69.66 处用"⊏"括号标出各视场的光束弥散，**±18 mm 视场处弥散 ≈5.7 mm** ——
这就是"虚焦"在图上的样子（共轭像面在 170.74，还差 101 mm）。

![光路图（本场景）](results/scenes/defocus_slice_z69/layout_rays.png)

![光路（optiland draw）](results/layout/draw_defocus_slice_z69.png)

### 6.10 锥光（conoscopic / Fourier）用法：公开广角镜头当锥光镜（`scripts/11_conoscope.py`）

镜头库里没有标注为 "conoscopic" 的公开处方（见 §7.10 的调研），但**广角/鱼眼镜头在前焦面工作时
天然就是锥光镜**——它们为控制畸变而满足正弦条件。用 `wide_angle_100fov`（f=0.6563 mm，设计视场
±50°）实测"角度→半径"映射：

| θ | 实测 y′ | \(f\sin\theta\) | \(f\tan\theta\) |
|---|---|---|---|
| 10° | 0.114 mm | 0.114 mm | 0.116 mm |
| 20° | 0.224 mm | 0.224 mm | 0.239 mm |
| 30° | 0.327 mm | 0.328 mm | 0.379 mm |
| 34°（本模型最大通过角） | 0.369 mm | 0.367 mm | 0.443 mm |

* **相对 \(f\sin\theta\) 的偏差 −0.12% … +1.92%**；同样这些点相对 \(f\tan\theta\) 是 −15.5% … −0.18%。
  → 这颗公开广角处方**在 34° 以内可以当锥光镜用**，半径就是 NA 的线性标尺（误差 <2%）。
* 34° 以上主光线被光阑边缘切掉：本处方没有机械口径，光阑是按参考 EPD(0.164 mm) 反解的，
  极端角度存在瞳孔像差；真正的锥光镜会按最大视场重新设计光阑。
* 后焦面照度（前方 65.6 mm 处 Ø78 mm 朗伯盘）呈标准锥光图案。

![锥光映射](results/conoscope_wide_angle_100fov.png)

### 6.11 虚焦 2：发光盘贴到 z=−5（`configs/scene_defocus2.yaml`）

同一个接收面（z=69.66），但把 Ø30 发光盘从 −60 mm 移到 **−5 mm**（远小于 f=50 mm）。
此时物在焦距内，出射光仍**发散**（近轴像面在 z=−16.9，是虚像），根本不成像。

| 光源 | E中心 W/m² | 峰值 W/m² | 成像功率 W | 左右不对称 | 有光像元 | 落到画幅 | 接收面弥散 |
|---|---|---|---|---|---|---|---|
| (1) 朗伯 | 2.171e−2 | 2.276e−2 | 1.7892e−5 | −0.0% | 100% | **20.6%** | **≈25.4 mm** |
| (2) NA=0.01 | 4.918e−3 | 8.683e−3 | 2.3977e−8 | −0.0% | **1.0%** | 86.5% | Ø≈2.5 mm 小斑 |
| (3) 偶极 `1+sinθcosφ` | 2.198e−2 | 2.635e−2 | 1.7901e−5 | **+29.1%** | 100% | 20.6% | ≈25.4 mm |
| (4) 偶极 `1+0.9cosφ` | 2.183e−2 | 4.275e−2 | 1.7890e−5 | **+131.5%** | 100% | 20.6% | ≈25.4 mm |

**最值得注意的一点：中心照度和 od=60 的虚焦片几乎一模一样（2.171e−2 vs 2.179e−2，差 0.4%）。**
原因是**光瞳限制**而不是物距限制：接收面固定 → 从接收面看出去的有效光瞳固定（本系统在该平面上被
机械口径进一步限制到 ≈3.5 mm 半径），源只要把光瞳填满，就有 \(E=\pi L\sin^2u'_{\rm eff}\)，与物距无关。
物距改变的是**弥散**和**落到画幅的比例**：

* 弥散：5.7 mm（od=60）→ **25.4 mm**（od=5），已经超过画幅半高 12 mm；
* 落到 36×24 的抽样功率：45.8% → **20.6%**（近 80% 的光被推到画幅外）；
* 偶极不对称不变（+29.1%）：因为能看到的角度范围仍由光瞳决定，与物距无关；
* NA=0.01 的小亮点位置和大小也几乎不变（仍是后焦面附近的过焦斑，1.0% 像元）。

![虚焦2 总览](results/scenes/defocus2/fig_overview.png)

![虚焦2 光路图](results/scenes/defocus2/layout_rays.png)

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
  并各跑一次"遮挡屏 ON / OFF"，复现 §6.6 的对比（实测：朗伯 直射/成像 = 5.61×，
  窄角度 8.12×；遮挡屏 ON 时直射恒为 0）。
* `configs/scene_illumination.yaml`：260×200 mm 大面积朗伯源 + 环形挡板 + 镜筒遮光罩，
  输出 135 全画幅照度图（中心 2.181e−2 W/m²，与 §6.4 一致；镜筒额外拦掉 5764 条视场外杂光）。
* `configs/scene_near_field.yaml`：**近场大光源**（Ø400 圆盘距前顶点 60 mm + Ø600 挡板，
  两者都远大于 36×24 像面），比较朗伯 / NA=0.01 / 方位偶极三种发光条件，见 §6.7。
* `configs/scene_defocus.yaml`：**虚焦切片**（物在 −60、镜头不重对焦、接收面仍在
  z=69.66 = 300 mm 物距的像面），圆盘 Ø60、挡板外径 25 mm，见 §6.9。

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
> 即使设了 `RadialAperture` 也不裁机械口径（实测 alive 恒 100%），所以 §6.8 的结论（自研裁、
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
  只把**光阑按参考 EPD 反解**（`0.5·EPD·|y_stop|`）。这与"会不会照度偏高"直接相关（见 §6.8）。
* **关于锥光镜头**：网上**没有**公开的 conoscopic 镜头处方（只有 Zemax 知识库的 "conoscopic sensor"
  示例、Thorlabs 的 f-theta 目录镜头、以及专利）。可用做法是拿广角/鱼眼处方当前焦面锥光镜，
  实测见 §6.10：`wide_angle_100fov` 在 34° 内满足正弦条件到 ±2%。
* **已知限制**：`ffl()`（前焦点）对 f<1 mm 的微型镜头仍不稳定（前焦点几乎贴在首面顶点，
  近轴求根退化），会返回 `nan`；这不影响视场/照度/逐光线计算，只影响"把物面放到前焦面"的用法——
  §6.10 因此改用**平行光束**测同一张角度映射（两者等价）。

---

## 8. 单位与约定

* 长度 mm，波长 nm，波长对外接口与 `opticalglass.calc_rindex` 一致（nm）。
* 光度/辐射度量用 SI：辐亮度 L W/(m²·sr)，强度 I W/sr，辐照度 W/m²。
  面光源的发光面积在 `sources.py` 内部换算成 m²（几何仍用 mm），避免 10⁶ 量级的单位错。
* 坐标：z 为光轴，首面顶点 z=0，物面 z=−300；`Surface.thickness` 是"到下一面的距离"，
  因此**像距存放在最后一个镜面的 thickness 上**。

---

## 9. 局限与后续

1. **无镀膜/吸收**：默认 100% 透过（可在 `tracer` 里给每面乘 Fresnel/透过率系数）。
2. **单色为主**：多光谱能力已具备（SPD + 逐光线色散），但报告中的照度数字都是 550 nm 单色。
3. **衍射 PSF 用近轴映射**：光阑网格 → 出瞳、平面参考波前，NA≈0.08 下误差 <1%。
4. **机械孔径是"光束落点+0.5 mm"反推的**（处方本身不含机械图），因此渐晕只来自光阑与 20° 以外的视场。
5. **围挡/杂光**：默认按"镜头外围有不透明环形挡板"处理（直射光被完全遮挡），挡板与光线反射、
   镜筒内壁散射都没有建模；去掉挡板的对比见 §6.6。
6. **像面视为理想平面探测器**，未计像素填充、微透镜、量子效率、散射杂光。
7. 正向蒙特卡洛的统计噪声与光线数成反比：单像元噪声 = 1/√N_bin，报告里所有曲线都标了归一化方式。

后续可加：真实镀膜透过率、多光谱/白光合成、MTF 与相对照度联合评估、非旋转对称（偏心/倾斜）面、
探测器 MTF（像素积分）与噪声模型。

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