# 自研引擎 vs optiland 0.6.3：近场四光源对拍

- 镜头：Cooke 三片式，物距 60 mm，像距 **152.7620 mm**，m = -2.20710，像面 z = 170.731 mm
- 每组 300,000 条光线，像元 0.25 mm；两组结果共用同一批抽样光线与同一个探测器

| 光源 | 自研 alive | optiland alive | 共同 alive | Δ落点 max | Δ rms | E中心(自研) | E中心(opti同口径) | E中心(opti自身口径) | 功率(自研) | 功率(opti同口径) | 图相对差 |
|---|---|---|---|---|---|---|---|---|---|---|
| 1_lambertian | 92.5% | 100.0% | 92.5% | 1.6e-01 µm | 9.9e-02 µm | 3.0410e-03 | 3.0410e-03 | 3.3756e-03 | 2.605e-06 | 2.605e-06 | 1.20% |
| 2_na001 | 71.1% | 100.0% | 71.1% | 1.5e-01 µm | 1.0e-01 µm | 6.3571e-05 | 6.3595e-05 | 6.3595e-05 | 2.400e-08 | 2.400e-08 | 0.83% |
| 3_dipole | 92.5% | 100.0% | 92.5% | 1.6e-01 µm | 9.9e-02 µm | 3.0445e-03 | 3.0445e-03 | 3.3796e-03 | 2.605e-06 | 2.605e-06 | 1.21% |
| 4_dipole_ideal | 92.5% | 100.0% | 92.5% | 1.6e-01 µm | 9.9e-02 µm | 3.0976e-03 | 3.0976e-03 | 3.4378e-03 | 2.602e-06 | 2.602e-06 | 1.49% |

## optiland 原生非序列（NSQ）
- `sequential_to_nonsequential` + `NSQScene.trace`：**失败** —— NonWatertightVolumeError: Volume boundary failed the inside/outside ray-parity check: a ray cast from the estimated interior point [-3.469446951953614e-16, 1.2894777838094265e-16, 3.4984812309391295] in direction [0.18881711923692265, -0.19839032737660414, 0.9617636786063786] crossed the boundary 0 times (expected an odd, nonzero count for a point inside a closed, consistently outward-oriented solid). This usually means a gap in the boundary, a surface with an unexpectedly flipped normal, or that the estimated interior point is not actually inside the solid.

## 图
- `optiland_compare_layout_optiland.png`：optiland 自己的 `draw()` 光线图
- `optiland_compare_layout_ours.png`：我们的近场物理布局（Ø400 盘 + Ø600 挡板）
- `optiland_compare_maps.png`：三种口径下的照度图
- `optiland_compare_profile.png`：过中心行剖线
