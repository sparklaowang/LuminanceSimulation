# 工程结构与调用关系

本文件描述 `LuminanceSimulate` **当前的**代码结构与运行时调用链，用于改动前快速定位"该动哪个文件、谁会受影响"。
图用 Mermaid 编写，VSCode（Markdown Preview Mermaid Support）与 GitHub / GitLab 均可直接渲染。

---

## 1. 一句话职责

`src/lenssim` 是一个**自研的顺序光线追迹内核 + 像面辐照度蒙特卡洛仿真**库；
`scripts/` 是**实验/验证脚本层**（不含业务逻辑，只负责参数、绘图、落盘）；
`configs/*.yaml` 是**声明式场景**，由 `scene.py` 翻译成对象图后交给脚本执行。

坐标与单位约定（全仓库统一）：**光轴为 +z，首面顶点 z=0，长度 mm，波长 nm，功率 W，辐亮度 W/(m²·sr)**。

---

## 2. 目录职责

| 路径 | 职责 | 是否含物理逻辑 |
|---|---|---|
| `src/lenssim/system.py` | `Surface` 数据模型 + `LensSystem`（近轴量、入瞳/出瞳、对焦） | 近轴光学 |
| `src/lenssim/tracer.py` | numpy 向量化顺序追迹内核；`TraceResult` / `TraceSystem` 便捷封装 | **真实光线** |
| `src/lenssim/tracer_numba.py` | numba 标量 jit 内核，宣称与 `tracer.py` 逐条等价 | **真实光线**（第二份实现） |
| `src/lenssim/glass.py` | 玻璃色散（opticalglass 优先，内置 Sellmeier 兜底） | 材料 |
| `src/lenssim/baffle.py` | 遮挡屏几何（annulus / disc / tube）+ 线段拦截判定 | 遮挡 |
| `src/lenssim/sources.py` | 点光源 / 朗伯面光源，含"瞄准入瞳"的重要性抽样与角向分布 | 辐射度采样 |
| `src/lenssim/spectrum.py` | 离散功率谱 SPD 与逐光线波长抽样 | 光谱 |
| `src/lenssim/detector.py` | 像面分箱 → 辐照度/分波长通道/CSV/NPZ | 统计 |
| `src/lenssim/analysis.py` | 弥散斑、圈入能量、Airy 参考、cos⁴、Strehl 近似、平面拟合 | 后处理（无状态） |
| `src/lenssim/diffraction.py` | 光阑网格瞄准 → OPD → FFT → PSF / Strehl / 对焦扫描 | 波动光学 |
| `src/lenssim/straylight.py` | 不经镜头的直射杂光解析积分（用 `Baffle` 做线段遮挡） | 辐射度积分 |
| `src/lenssim/simulate.py` | 蒙特卡洛主循环：抽样→追迹→分箱→能量核算；引擎选择 | 编排 |
| `src/lenssim/scene.py` | YAML/JSON 场景 → `LensSystem`/光源/探测器/挡板；`auto` 值解析 | 装配 |
| `src/lenssim/fileio/` | `.zmx`（Zemax）/ `.seq`、`.len`（CODE V）/ `.json` 读写与不支持特性报错 | 序列化 |
| `src/lenssim/optics3d.py` | 带姿态的三维元件（球面/平面镜、平面反射光栅、探测面）+ 顺序/最近交点两种光路顺序 | 离轴 3D 追迹 |
| `src/lenssim/spectrometer.py` | Czerny-Turner 布局解析解算、自动对焦、色散标定、面积×立体角辐亮度抽样 | 离轴装配 + 辐射度 |
| `scripts/` | 00~13 编号脚本：自检、对拍、出图、报告 | 无 |
| `configs/` | 五份场景配置（散焦、圆盘发光、广角、近场、照明） | — |
| `data/` | 镜头处方（`lenses/*.json`）与光谱 CSV | — |
| `results/` | 所有产物（PNG / NPZ / CSV / JSON / MD） | — |

---

## 3. 模块依赖图

箭头 **A → B 表示 A 依赖 B**。实线为模块级 `import`，虚线为函数体内的**懒加载**——虚线存在的唯一原因就是打断循环导入。

```mermaid
flowchart TB
    subgraph L0["① 叶子模块（无内部依赖）"]
        glass["glass.py<br/>玻璃色散"]
        analysis["analysis.py<br/>弥散斑/圈入能量/cos⁴"]
        spectrum["spectrum.py<br/>SPD 与波长抽样"]
        detector["detector.py<br/>像面分箱"]
        baffle["baffle.py<br/>遮挡屏几何"]
        sources["sources.py<br/>点源/朗伯面源"]
    end

    subgraph L1["② 系统与追迹内核"]
        system["system.py<br/>Surface + LensSystem"]
        tracer["tracer.py<br/>numpy 顺序追迹"]
        numba["tracer_numba.py<br/>numba 顺序追迹"]
    end

    subgraph L2["③ 物理通道与 IO"]
        diffraction["diffraction.py<br/>OPD → PSF"]
        straylight["straylight.py<br/>解析直射杂光"]
        fileio["fileio/<br/>zmx / seq / json"]
    end

    subgraph L3["④ 装配与流程"]
        simulate["simulate.py<br/>蒙特卡洛主循环"]
        scene["scene.py<br/>场景配置 → 对象图"]
        api["__init__.py<br/>公开 API"]
    end

    subgraph L4["⑤ 离轴 3D 分支（不共用共轴内核）"]
        optics3d["optics3d.py<br/>带姿态元件 + 非顺序追迹"]
        spectrometer["spectrometer.py<br/>Czerny-Turner 布局 + 辐亮度抽样"]
    end

    system --> glass
    fileio --> glass
    tracer --> system
    numba --> tracer
    numba --> baffle
    diffraction --> analysis
    diffraction --> system
    diffraction --> tracer
    straylight --> system
    fileio --> system
    simulate --> system
    simulate --> tracer
    simulate --> detector
    simulate --> spectrum
    scene --> baffle
    scene --> detector
    scene --> sources
    scene --> spectrum
    scene --> system
    api --> system
    api --> tracer
    api --> spectrum
    api --> sources
    api --> detector
    api --> fileio
    api --> optics3d
    api --> spectrometer

    spectrometer --> optics3d

    system -.->|"懒加载: from_file / save"| fileio
    system -.->|"懒加载: solve_image_distance / scale_stop_to_na"| tracer
    scene -.->|"懒加载: focus.mode=diffraction_best"| diffraction
    simulate -.->|"懒加载: engine=auto 时探测 numba"| numba
```

要点：

* **L0 全部可独立单测**，`analysis.py` / `spectrum.py` / `detector.py` 甚至不 import 任何内部模块。
* 两处真实循环依赖：`system ⇄ tracer`、`system ⇄ fileio`，均靠函数内 `import` 打破——**改动这两个模块的 import 结构时容易踩到**。
* `tracer_numba` 只依赖 `baffle` 和 `tracer`（复用 `TraceResult`、`_baffles_per_surface`），不复用任何求交代码：**求交/折射数学在 `tracer.py` 与 `tracer_numba.py` 中各写一遍**。
* `optics3d` 是**另一套独立几何内核**：不 import `system`/`tracer`，自己定义 `Element`/`Trace3D`；它也不共用三处挡板路径——3D 分支目前没有挡板概念（口径裁剪靠 `Element.aperture`）。

---

## 4. 核心对象关系

```mermaid
classDiagram
    class Surface {
        +float radius
        +float thickness
        +str glass
        +float semi_aperture
        +bool is_stop
        +bool is_image
        +float curvature
        +bool is_plane
        +to_dict()
        +from_dict()
    }

    class LensSystem {
        +list surfaces
        +ndarray z
        +int stop_index
        +float image_distance
        +float efl(wl)
        +index_after(i, wl)
        +paraxial_ray(wl, y0, u0, od)
        +entrance_pupil(wl, od)
        +exit_pupil(wl)
        +solve_image_distance(wl, od)
        +from_file(path)
    }

    class Baffle {
        +str kind
        +float z
        +float r_inner
        +float r_outer
        +float z_start
        +float z_end
        +blocks_segment(pos, dirs, len)
    }

    class TraceResult {
        +ndarray hit
        +ndarray directions
        +ndarray opl
        +ndarray alive
        +ndarray blocked_at
        +ndarray baffle_blocked
        +dict records
        +blocked_summary()
        +baffle_summary()
    }

    class TraceSystem {
        +LensSystem system
        +list baffles
        +image_space_na(wl, od)
        +spot(wl, od, field)
        +fan(wl, od, field)
    }

    class NumbaTracer {
        +ndarray zs
        +ndarray radius
        +ndarray semi
        +ndarray seg_baf
        +glass_table(wl)
        +trace(origin, dirs, wl, chunk)
    }

    class Detector {
        +tuple x_limits
        +tuple y_limits
        +float bin_size
        +ndarray power
        +ndarray counts
        +dict channel_power
        +accumulate(x, y, w, wl)
        +irradiance()
    }

    class Spectrum {
        +ndarray wls_nm
        +ndarray weights
        +parse(spec)
        +sample(n, rng)
    }

    class Scene {
        +LensSystem system
        +list baffles
        +dict sources
        +dict receivers
        +list runs
        +dict simulation
        +build_source(name)
        +build_detector(receiver)
        +system_at_receiver(receiver)
    }

    LensSystem "1" o-- "n" Surface
    LensSystem ..> TraceResult : trace()
    TraceSystem --> LensSystem
    NumbaTracer --> LensSystem
    NumbaTracer ..> Baffle : seg_baf 索引
    Scene --> LensSystem
    Scene --> Baffle
    Scene --> Spectrum
    Scene ..> Detector : build_detector
```

**关键结构事实**：`Baffle` 与 `Surface` **没有共同基类，也不在同一个列表里**。

* `LensSystem.surfaces` 是**有序**面序列（决定追迹顺序、近轴链路、`surfaces[-2]` 是最后一个镜面）。
* `Scene.baffles` 是**独立**的挡板列表，追迹时由 `tracer._baffles_per_surface()` 按 z 区间分配到"可能相交的追迹段"上（`baffle.py` 的 `tube` 覆盖 z 区间，`annulus/disc` 是单点 z）。
* 挡板因此是**非顺序**元素：可以落在两个面之间、可以被多个段共享、不参与折射和近轴计算。

**上图的另一端还有一个独立的对象族**（离轴 3D，未画入同一张图以免混淆依赖方向）：
`Spectrometer` 持有 `CTDesign`（设计参数）→ `CTLayout`（主光线关键点）→ `list[Element]` +
`System3D`，并向外提供 `SlitBundle`（狭缝抽样）。`Element` 把“面”与“姿态”合为一体，
而 `Surface` 只有“半径 + 厚度”，与 `LensSystem.z` 的 cumsum 一起才构成位置——这是两个
对象族不能互换的根本原因。

---

## 5. 运行时调用链（主路径）

```mermaid
sequenceDiagram
    autonumber
    participant CLI as 07_run_scene / CLI
    participant SC as scene.load_scene
    participant FIO as fileio.read_lens
    participant SY as LensSystem
    participant BA as baffle.build_baffle
    participant MC as simulate.run_monte_carlo
    participant SRC as sources.*
    participant SP as Spectrum
    participant TR as tracer / NumbaTracer
    participant DET as Detector
    participant SL as straylight

    CLI->>SC: load_scene(configs/*.yaml)
    SC->>FIO: 按后缀读处方 (.json/.zmx/.seq)
    FIO->>SY: 构造 LensSystem（面表 + 玻璃名）
    SC->>SY: set_stop_semi_aperture / image_distance / solve_image_distance
    SC->>BA: 解析挡板（r_inner=auto → 前组口径，z=auto → 像面）
    SC-->>CLI: Scene（system/baffles/sources/receivers/runs/simulation）
    CLI->>DET: build_detector(receiver)
    CLI->>SRC: build_source(source) — 窄发散角时需入瞳半径

    CLI->>MC: run_monte_carlo(system, source, spectrum, detector, ...)
    MC->>SY: entrance_pupil(wl_ref, object_distance)
    loop 每块 chunk 条光线
        MC->>SRC: sample(nc, z_ep, r_ep, rng) → origin, dirs, weight
        MC->>SP: sample(nc, rng) → 每条光线一个 λ
        MC->>TR: trace(origin, dirs, wl)
        Note over TR: 逐面：求交 → 挡板拦截 → 口径裁剪<br/>→ 法线 → Snell → 光程累加
        TR-->>MC: TraceResult(hit, alive, opl, blocked_at, baffle_blocked)
        MC->>DET: accumulate(hit[alive & in_range], weight, wl)
    end
    MC-->>CLI: MCResult（功率、透过率、被挡统计、引擎名）

    CLI->>SL: direct_irradiance(system, detector, source, baffles)
    SL->>BA: blocks_segment() 解析判定（不追迹）
    SL-->>CLI: 直射杂光 E / power
```

### 5.1 内核内部的一次迭代（`tracer._trace_chunk` / `_trace_batch`）

单个面的处理顺序是固定的，两个内核逐条对应：

```
for i, surf in enumerate(system.surfaces):
    z_i = system.z[i]
    1. 求交        ：平面 t=(z_i-pz)/dz ；球面解一元二次，取近根
    2. 挡板拦截    ：本段分配的挡板逐个 blocks_segment()，命中则记 baffle_blocked 并终止
    3. 口径裁剪    ：r_hit > surf.semi_aperture → 记 blocked_at=i，终止（渐晕）
    4. 记录（可选） ：i ∈ record_indices 时存 (hit, opl)
    5. 像面         ：surf.is_image → 存位置后 continue（不折射）
    6. 法线         ：平面恒 (0,0,-1)；球面 (hit-center)/R，统一翻到入射侧
    7. 折射         ：Snell，n1=当前介质，n2=index_after(i, λ)；TIR → 记 blocked_at=i，终止
    8. 光程累加    ：opl += n_cur * t（在 3 之前完成）
```

---

## 6. 并行的"光路通道"（共轴四条 + 离轴一条）

同一个物理问题在本仓库里由四个共轴通道（另加一条离轴分支，见 6.1）回答，**互不复用代码**，这是理解调用的关键。其中“顺序追迹”有两个引擎实现（numpy / numba），接口与结果字段一致：

| 通道 | 入口 | 输入 | 输出 | 何时被调用 |
|---|---|---|---|---|
| **近轴** | `LensSystem.paraxial_*` `entrance_pupil` `exit_pupil` | `Surface` 序列 + λ | EFL/BFD/入瞳/放大率/像距初值 | 定口径、对焦初值、光源瞄准入瞳、`diffraction` 映射 |
| **顺序追迹** | `tracer.trace`（numpy） | origin/dirs/λ | `TraceResult` | 需要 `records`（逐面记录）时；无 numba 时 |
| **顺序追迹** | `tracer_numba.NumbaTracer.trace` | 同上 | `TraceResult`（`records` 为空） | `engine=auto` 且 numba 可用（默认） |
| **衍射** | `diffraction.sample_pupil_grid` → `psf_from_opd` | 光阑网格 + OPD | PSF / Strehl / 环围能量 | `focus.mode=diffraction_best`、点光源衍射图 |
| **解析直射** | `straylight.direct_irradiance` | 源 + 挡板 + 探测器网格 | 直射辐照度 | `simulation.direct_light=true` 且非点光源 |

`diffraction` 本身**不是**独立物理通道，它建立在 `tracer` 之上：先用"瞄准迭代"（数值雅可比 + Newton）让光线精确穿过光阑平面网格点，再用 `records[stop_index]` 拿光程。

### 6.1 第五条通道：离轴 3D（`optics3d` + `spectrometer`）

上面四条都建立在 `LensSystem`（共轴、旋转对称、球心在光轴上、面按厚度串联）之上。
Czerny-Turner 这类离轴系统不满足这些前提，所以另有一条**完全独立**的分支：

| 通道 | 入口 | 输入 | 输出 | 何时被调用 |
|---|---|---|---|---|
| **离轴 3D** | `spectrometer.Spectrometer.trace` → `optics3d.System3D.trace` | `SlitBundle`（狭缝面积×立体角抽样）+ 逐光线 λ | `optics3d.Trace3D`（`hit` / `uv` / `weights` / `n_bounce`） | `13_ct_spectrometer.py` |

两个关键差异：

* **光路顺序**：`order="sequential"` 按 `elements` 顺序交互（漏过任一元件的判定为渐晕，
  由 `strict=True` 处理）；`order="nearest"` 每步对所有元件求最近正交点，能暴露跳过
  元件的鬼像路径——共轴内核 `tracer.py` 做不到这件事。
* **权重来源**：不走 `sources.py` 的"瞄准入瞳"抽样，而走 `build_bundle()` 的
  **面积×立体角**（天线定理），因为离轴系统没有“入瞳圆盘”这个概念；辐亮度在
  狭缝面上定义，两条光线的功率只取决于两端的面积元、衍射角余弦与距离平方。

与外部库的边界：optiland 0.6.3 的 `nonsequential` 子包在结构上比这里完整（散射 BSDF、镀膜、
体积吸收、lux 单位、torch 可微），但它是预发布 API，且组件里**没有光栅**——带光栅的离轴
系统（光谱仪）目前只能在本仓的 `optics3d` 里跑。两边互补：设计优化用 optiland，光度学
蒙特卡洛用这里。


---

## 7. 挡板（Baffle）的三条传参路径

挡板不进入 `LensSystem`，因此需要在三处显式传递——**改动挡板相关逻辑时最容易漏改的地方**：

```mermaid
flowchart LR
    S["Scene.baffles"]
    S -->|"run_monte_carlo(baffles=...)"| A["numpy: trace(..., baffles=)"]
    S -->|"run_monte_carlo(baffles=...)"| B["numba: NumbaTracer(system, baffles)"]
    S -->|"07_run_scene: direct_irradiance(baffles=)"| C["straylight 解析积分"]
    S -.->|"未传（不含挡板）"| D["system.solve_image_distance<br/>system.scale_stop_to_na<br/>diffraction.focus_scan"]
    T["TraceSystem(system, baffles)"] -->|"spot / fan / image_space_na"| A
```

结合源码可确认两个**行为事实**：

1. **对焦与 NA 标定不看挡板**。`system.py` 全文不含 `baffle` 字样；`solve_image_distance()` 内部调用 `trace(...)` 未传 `baffles`，`scale_stop_to_na()` 构造 `TraceSystem(self)` 也未传。即"最佳像距"是**不考虑遮挡屏渐晕**的结果。
2. **`TraceSystem` 是第三处独立持有 baffles 的对象**，与 `run_monte_carlo` 的传参互不相干；`TraceSystem` 只被 `spot/fan/image_space_na` 与 `scale_stop_to_na` 使用。

---

## 8. 脚本层流水线

脚本编号即执行顺序，除 `_common.py` 外都是 `main()` + CLI 参数。

| 脚本 | 职责 | 依赖的库模块 |
|---|---|---|
| `00_fetch_prescription.py` | 从 optiland 公开样例导出本仓库 JSON 处方，并按 footprint 反解各面有效口径 | `system`, `tracer`，`optiland`（可选，有兜底） |
| `00_make_spectra.py` | 生成示例 SPD CSV | — |
| `00_selftest.py` | **解析解自检**：Snell、单球面焦点、Airy、朗伯定标、分箱语义 | `glass`, `tracer`, `sources`, `detector`, `diffraction` |
| `01_validate_system.py` | **跨引擎对拍**：与 rayoptics / optiland 逐光线对齐 + 近轴判据 | `tracer`, `system`, `analysis` |
| `02_point_source.py` | 点光源弥散斑 + 可选衍射 PSF | `tracer`, `analysis`, `diffraction` |
| `03_area_source.py` | 朗伯面光源像面照度 | `sources`, `spectrum`, `detector`, `simulate`, `analysis` |
| `04_draw_layout.py` | 光路图（全视场光扇 + 镜头放大） | `_common.draw_*`, `tracer` |
| `05_make_report.py` | 汇总各步 JSON → `results/report.md` | — |
| `06_disc_emission_compare.py` | 朗伯 vs NA=0.01 vs 围挡的作用 | `sources`, `simulate`, `straylight` |
| `07_run_scene.py` | **通用场景运行器**（唯一入口级脚本） | `scene`, `simulate`, `straylight` |
| `08_optiland_compare.py` | 近场四光源场景与 optiland 端到端对拍 | `scene`, `simulate`, `optiland` |
| `09_draw_optiland.py` | 用 optiland 渲染光路（复用本仓库场景） | `scene`, `optiland` |
| `10_lens_library.py` | 批量导出镜头库并做双重校验 | `fileio`, `system` |
| `11_conoscope.py` | 锥光/傅里叶用法验证（角度→半径映射） | `scene`, `simulate` |
| `12_import_lens.py` | `.zmx`/`.seq` 导入 + 往返自检 | `fileio` |
| `_common.py` | 路径、`argparse`、matplotlib 风格、`draw_system`/`draw_fan` | `system`, `tracer` |

**没有 `tests/` 目录**：验证全部由 `00_selftest`（解析解）、`01_validate_system`（跨引擎）、`08_optiland_compare`（端到端）、`12_import_lens`（往返）四个脚本承担。改内核后应至少跑 `00` 与 `01`。

---

## 9. 场景配置 → 运行组合

`configs/*.yaml` 的顶层结构与代码的对应关系：

```mermaid
flowchart LR
    CFG["configs/scene_*.yaml"] --> LENS["lens<br/>prescription | surfaces<br/>stop / focus / scale"]
    CFG --> BAF["baffles[]<br/>annulus | disc | tube"]
    CFG --> SRC["sources[]<br/>disc | rect | point<br/>emission: na / pattern / expr"]
    CFG --> RCV["receivers[]<br/>z / size | half_width / bin"]
    CFG --> RUN["runs[]<br/>source -> receiver<br/>baffles: true/false"]
    CFG --> SIM["simulation<br/>rays / chunk / seed<br/>direct_light / inflate"]

    LENS -->|"_build_system()"| SY["LensSystem"]
    BAF -->|"build_baffle()"| BL["list[Baffle]"]
    SRC -->|"Scene.build_source()"| SO["LambertianSource | PointSource"]
    RCV -->|"Scene.build_detector()"| DE["Detector"]
    RUN -->|"run_index"| MC["run_monte_carlo()"]
    SIM --> MC
    SY --> MC
    BL --> MC
    SO --> MC
    DE --> MC
```

`runs` 缺省时按 `sources × receivers` 全组合展开；`baffles: false` 只影响该次运行，用于"围挡 ON/OFF"对比。
产物落在 `results/scenes/<scene.name>/`：`resolved_scene.yaml`（含 `auto` 的实际取值）、`summary.csv/.md`、`run_<label>.npz`、`fig_<label>.png`、`fig_overview.png`。

---

## 10. 依赖与环境

* conda 环境名 `lenssim`（`environment.yml`，Python 3.11）。
* 纯计算只需 `numpy / scipy / matplotlib / pandas`。
* `optiland / rayoptics / opticalglass` 只用于**处方来源、玻璃目录、跨引擎校验**——自研内核不依赖它们（`glass.py` 在 `opticalglass` 缺失时回退内置 Sellmeier）。
* `numba` 是**可选加速**：装了就 `engine=auto` 走 `tracer_numba`，没装自动回退 numpy 内核。

---

## 11. 已知结构问题（改动时的注意点）

| # | 问题 | 影响面 |
|---|---|---|
| 1 | `tracer.py` 与 `tracer_numba.py` 是**两份独立的物理实现**，且无 numpy↔numba 等价性测试 | 改任一份都可能静默发散 |
| 2 | `Surface` 用 `is_plane` 类型标签分派，全仓库 13 处分支；非球面被 fileio 解析后直接 `raise` | 加非球面/圆锥面需同时改 6 处 |
| 3 | `_trace_chunk` / `_trace_batch` 单函数承担 求交/挡板/口径/法线/Snell/光程/记录 | 可读性、可测性 |
| 4 | `blocked_at` 同时表示"口径渐晕"与"全反射"，无法从结果区分成因 | 统计与诊断 |
| 5 | baffles 需在三处独立传递，`system.py` 的对焦/NA 链路不含挡板 | 易漏改、语义不一致 |
| 6 | `Baffle` 与 `Surface` 无共同抽象（前者只有 `blocks_segment`，后者只有数据 + tracer 内联分支） | 新增几何类型时无统一入口 |
| 7 | `optics3d` 与 `tracer` 是两套独立几何内核，**不共用任何求交代码**；`optics3d` 只有球面/平面 + 平面光栅 | 修一处物理不会同步另一处 |
| 8 | `spectrometer` 的布局是**解析构造 + 1D 对焦扫描**，没有任何像差优化 | C-T 的像散/彗差原样保留（400–700 nm 两端 FWHM 从 0.76 涨到 2.4 nm） |

> 抽象层次的取舍（为什么不该给 `Surface` / `Baffle` 造一个共同基类、以及 numba 对多态内核的硬约束）见对话记录；上表只陈述现状事实。