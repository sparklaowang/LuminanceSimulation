# 与 optiland 对拍

## 6.8 自研引擎 vs optiland 0.6.3：近场四光源对拍（`scripts/08_optiland_compare.py`）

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

![布局（optiland draw）](../../results/optiland/optiland_compare_layout_optiland.png)

![布局（本仓库）](../../results/optiland/optiland_compare_layout_ours.png)

![照度对比](../../results/optiland/optiland_compare_maps.png)

延展阅读：C-T 光谱仪（§6.12）为什么没有直接调 optiland 的 tracer，见
[Czerny-Turner 说明](ct-spectrometer.md)。

---

返回 [结果索引](README.md) · [README](../../README.md)