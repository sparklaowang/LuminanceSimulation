# 场景 `defocus_slice_z69` 运行汇总

```
场景 'defocus_slice_z69'  （configs）
  光谱      : 单色 550.0 nm
  镜头      : Cooke 三片式 50mm F/5（Cooke 40 degree field）
    EFL=50.0000 mm, F/#(∞)=5.0000, EPD=10.0000 mm, 前组通光半径=8.850 mm
    物距=60.000 mm -> 像距=42.2078 mm, m=-2.20710
  遮挡屏    : 1 块
    - annulus 'mount': z=0 mm, 通光 r<8.85 mm, 外径 25 mm
  发光面    : 4 个
    - disc_lambertian: disc Ø60 mm @ z=-60, L=1.0 W/(m²sr), 发光=朗伯, 抽样域半径=30
    - disc_na001: disc Ø60 mm @ z=-60, L=1.0 W/(m²sr), 发光=NA=0.01
    - disc_dipole: disc Ø60 mm @ z=-60, L=1.0 W/(m²sr), 发光=角向分布 azimuth_dipole (k=1.0), 抽样域半径=30
    - disc_dipole_ideal: disc Ø60 mm @ z=-60, L=1.0 W/(m²sr), 发光=角向分布 1 + 0.9*cos(phi) (k=0), 抽样域半径=30
  接收体    : 1 个
    - sensor_135: z=69.659 mm, 36×24 mm, bin=0.1 mm
      ↳ 该接收体把像面从 z=60.177 移到 z=69.659 mm（等效像距 51.6898 mm，处方原值 42.2078 mm）
  运行组合  : 4 组
    - 1_lambertian: disc_lambertian -> sensor_135
    - 2_na001: disc_na001 -> sensor_135
    - 3_dipole: disc_dipole -> sensor_135
    - 4_dipole_ideal: disc_dipole_ideal -> sensor_135
```

| 运行 | 发光面 | 接收体 | 遮挡屏 | 成像中心 W/m² | 成像峰值 W/m² | 成像功率 W | 左右不对称 % | 直射均值 W/m² | 直射功率 W | 直射/成像 | 到像面 % | 被挡板挡 % |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| 1_lambertian | disc_lambertian | sensor_135 | ON | 2.1791e-02 | 2.2566e-02 | 1.7891e-05 | -0.0 | 2.2327e-05 | 1.9291e-08 | 0.00108 | 45.8 | 0.07 |
| 2_na001 | disc_na001 | sensor_135 | ON | 4.9283e-03 | 8.8040e-03 | 2.3976e-08 | -0.0 | 0.0000e+00 | 0.0000e+00 | 0 | 71.0 | 0.00 |
| 3_dipole | disc_dipole | sensor_135 | ON | 2.1810e-02 | 2.6417e-02 | 1.7892e-05 | +29.1 | 2.2328e-05 | 1.9292e-08 | 0.00108 | 45.8 | 0.07 |
| 4_dipole_ideal | disc_dipole_ideal | sensor_135 | ON | 2.1833e-02 | 4.2441e-02 | 1.7892e-05 | +131.5 | 2.2342e-05 | 1.9304e-08 | 0.00108 | 45.8 | 0.07 |

说明：直射分量由 `straylight.py` 解析计算（只在遮挡屏关闭时有值）；成像分量由顺序追迹的蒙特卡洛给出。