# 场景 `disc_emission_baffle` 运行汇总

```
场景 'disc_emission_baffle'  （configs）
  光谱      : 单色 550.0 nm
  镜头      : Cooke 三片式 50mm F/5（Cooke 40 degree field）
    EFL=50.0000 mm, F/#(∞)=5.0000, EPD=10.0000 mm, 前组通光半径=8.850 mm
    物距=300.000 mm -> 像距=51.6898 mm, m=-0.19036
  遮挡屏    : 1 块
    - annulus 'lens_mount': z=0 mm, 通光 r<8.85 mm, 外径 1e+06 mm
  发光面    : 2 个
    - disc_lambertian: disc Ø150 mm @ z=-300, L=1.0 W/(m²sr), 发光=朗伯
    - disc_na001: disc Ø150 mm @ z=-300, L=1.0 W/(m²sr), 发光=NA=0.01
  接收体    : 2 个
    - full_frame: z=像面(69.659) mm, 36×24 mm, bin=0.25 mm
    - spot: z=像面(69.659) mm, 5×5 mm, bin=0.02 mm
  运行组合  : 4 组
    - lambert_baffled: disc_lambertian -> full_frame
    - lambert_no_baffle: disc_lambertian -> full_frame  [关掉遮挡屏]
    - na001_baffled: disc_na001 -> spot
    - na001_no_baffle: disc_na001 -> full_frame  [关掉遮挡屏]
```

| 运行 | 发光面 | 接收体 | 遮挡屏 | 成像中心 W/m² | 成像峰值 W/m² | 成像功率 W | 左右不对称 % | 直射均值 W/m² | 直射功率 W | 直射/成像 | 到像面 % | 被挡板挡 % |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| lambert_baffled | disc_lambertian | full_frame | ON | 2.1648e-02 | 2.2620e-02 | 1.2445e-05 | +0.1 | 0.0000e+00 | 0.0000e+00 | 0 | 86.8 | 0.00 |
| lambert_no_baffle | disc_lambertian | full_frame | OFF | 2.1799e-02 | 2.2692e-02 | 1.2449e-05 | -0.1 | 8.0874e-02 | 6.9875e-05 | 5.61 | 86.8 | 0.00 |
| na001_baffled | disc_na001 | spot | ON | 8.7895e-03 | 9.3582e-03 | 2.3986e-08 | +0.1 | 0.0000e+00 | 0.0000e+00 | 0 | 35.7 | 9.41 |
| na001_no_baffle | disc_na001 | full_frame | OFF | 4.7109e-03 | 8.4574e-03 | 2.3965e-08 | +0.4 | 2.2530e-04 | 1.9466e-07 | 8.12 | 35.7 | 0.00 |

说明：直射分量由 `straylight.py` 解析计算（只在遮挡屏关闭时有值）；成像分量由顺序追迹的蒙特卡洛给出。