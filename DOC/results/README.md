# 实验结果与解读

`README.md` 第 6 章的拆分版：README 只保留结论速览与使用手册，全部数据、表格与图放在这里，
便于单独查阅与更新。

> 文中 `results/...`、`scripts/...`、`configs/...` 路径**均相对仓库根**；图片用 `../../` 前缀指回
> `results/`，所以在本目录下也能直接渲染。所有产物由对应脚本重跑即可刷新。

| 文件 | 内容 | 对应脚本 / 产物目录 |
|---|---|---|
| [成像与照度](imaging.md) | 光路图、点光源（几何 / 衍射）、大面积朗伯源、圆盘源、cos⁴ 小孔径极限 | `02`/`03`/`04`；`results/layout`、`results/point_source`、`results/area_source` |
| [发光特性与遮挡](emission-stray.md) | 朗伯 vs 窄发散角、镜头外围挡、近场大光源（2e9 光线）、方位偶极 | `06`；`configs/scene_near_field.yaml`；`results/disc_emission`、`results/scenes/near_field_big_source` |
| [与 optiland 对拍](crossvalidation.md) | 逐光线落点、照度四位有效数字对比、"谁负责裁光" | `08`；`results/optiland` |
| [虚焦与锥光](defocus-conoscope.md) | 虚焦切片（od=60 / od=5）、锥光（Fourier）角度→半径映射 | `07`（两个 defocus 场景）、`11`；`results/scenes/defocus*` |
| [Czerny-Turner 光谱仪](ct-spectrometer.md) | 离轴 + 非顺序追迹、色散与分辨率、2856 K 焦面辐照度 | `13`；`results/ct_spectrometer` |

工程结构（模块依赖、对象关系、五条光路通道）见 [`../infrastructure/README.md`](../infrastructure/README.md)；
返回 [README](../../README.md)。