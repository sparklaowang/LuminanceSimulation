# 成像与照度

## 6.1 光路（`results/layout/fig_layout.png`）

![光路](../../results/layout/fig_layout.png)

全视场光扇 + 镜头局部放大；可见光阑位于负片后表面，三片均为球面。

## 6.2 点光源（合焦，`results/point_source/point_source_geom.png` + `.csv` / `point_source_profile.csv`）

* 抽样 2×10⁶ 条，91.6% 到达像面；投向入瞳的功率 8.585e−4 W（I=1 W/sr），其中 91.6% 落在 ±20 µm 视窗内。
* **几何弥散斑**：RMS 4.48 µm、最大 8.40 µm；峰值照度 4.37e7 W/m²。
* Airy 半径（3.98 µm）内只圈入 **45.3%**（理想为 83.8%），说明弥散斑已大于衍射斑——
  这是"把无限远设计拿到 0.19× 用"的必然结果（球差未校正）。

![点光源](../../results/point_source/point_source_geom.png)

## 6.3 点光源（衍射，`--diffraction`，`results/point_source/point_source_diffraction.png`）

* 出瞳 z=9.22 mm、半径 5.117 mm，z_ref=60.14 mm → 反推 Airy 半径 3.95 µm（与解析 3.98 µm 一致）。
* Strehl 扫描发现**衍射最佳焦比几何最佳焦前移 0.30 mm**（51.39 mm），此处 Strehl=**0.351**、RMS 波像差 **0.176 λ**。

![衍射](../../results/point_source/point_source_diffraction.png)

> 解读：几何 RMS 最小（把光线"能量重心"压最紧）与 Strehl 最大（把波前压最平）不是同一个面，
> 这在三阶球差主导时很典型。做大光圈成像评估时，应以 Strehl/MTF 最佳焦为准。

## 6.4 大面积朗伯源（`results/area_source/area_source_large_map.png`）

源 260×200 mm 充满画幅，L=1 W/(m²·sr)，探测器 = 36×24 mm，0.25 mm 分箱，1.6×10⁷ 条光线。

| 量 | 实测 | 参考 |
|---|---|---|
| 轴上辐照度 | **2.1715e−2 W/m²** | πL·sin²u′ = 2.2328e−2（近轴），**97.3%** |
| 等效像方 NA′ | 0.0831 | 近轴 0.0843（差异来自真实光瞳边缘/像差） |
| 0.7 视场（15.1 mm）相对照度 | **93.5%** | cos⁴=84.8%，cos²=92.1% |
| 全视场（21.3 mm）相对照度 | **84.0%** | cos⁴=73.0%，cos²=85.4% |
| 画幅内 min/max | 79.8% | 角部受轻微渐晕（±20° 设计视场外） |
| 小孔径对照（光阑 1/5，NA′=0.017） | **74.7%** | cos⁴=75.4% —— 小孔径极限被复现 |

![大面积源](../../results/area_source/area_source_large_map.png)

> 解读：**cos⁴ 是小孔径近似**。把光阑缩到 1/5 后，实测相对照度几乎精确落在 cos⁴ 曲线上（74.7% vs 75.4%）；
> 而全孔径（NA′=0.084）时出瞳是大立体角，照度衰减明显更缓，落在 cos² 与 cos⁴ 之间。
> 所以"相对照度 = cos⁴"对这条 f/5 的镜头在 20° 画幅角上会**低估约 11 个百分点**。

## 6.5 圆盘朗伯源（`results/area_source/area_source_disc_map.png`）

源 Ø150 mm，0.19× 缩小成像：

* 像盘内平均照度 **2.144e−2 W/m²**（近轴理论 96.0%）。
* 像盘 50% 半径 **14.207 mm**，理论 |m|·R_src = **14.277 mm**（−0.5%）。
* 盘内照度平坦（边缘处略暗，符合相对照度趋势），边缘过渡在 0.05 mm 分箱 + 环平均尺度内完成。

![圆盘源](../../results/area_source/area_source_disc_map.png)

---

返回 [结果索引](README.md) · [README](../../README.md)