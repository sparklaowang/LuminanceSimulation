# 场景 `near_field_big_source` 运行汇总

```
场景 'near_field_big_source'  （configs）
  光谱      : 单色 550.0 nm
  镜头      : Cooke 三片式 50mm F/5（Cooke 40 degree field）
    EFL=50.0000 mm, F/#(∞)=5.0000, EPD=10.0000 mm, 前组通光半径=8.850 mm
    物距=60.000 mm -> 像距=152.7620 mm, m=-2.20710
  遮挡屏    : 1 块
    - annulus 'big_mount': z=0 mm, 通光 r<8.85 mm, 外径 300 mm
  发光面    : 4 个
    - disc_lambertian: disc Ø400 mm @ z=-60, L=1.0 W/(m²sr), 发光=朗伯, 抽样域半径=14
    - disc_na001: disc Ø400 mm @ z=-60, L=1.0 W/(m²sr), 发光=NA=0.01
    - disc_dipole: disc Ø400 mm @ z=-60, L=1.0 W/(m²sr), 发光=角向分布 azimuth_dipole (k=1.0), 抽样域半径=14
    - disc_dipole_ideal: disc Ø400 mm @ z=-60, L=1.0 W/(m²sr), 发光=角向分布 1 + 0.9*cos(phi) (k=0), 抽样域半径=14
  接收体    : 1 个
    - sensor_135: z=像面(170.731) mm, 36×24 mm, bin=0.05 mm
  运行组合  : 4 组
    - 1_lambertian: disc_lambertian -> sensor_135
    - 2_na001: disc_na001 -> sensor_135
    - 3_dipole: disc_dipole -> sensor_135
    - 4_dipole_ideal: disc_dipole_ideal -> sensor_135
```

| 运行 | 发光面 | 接收体 | 遮挡屏 | 成像中心 W/m² | 成像峰值 W/m² | 成像功率 W | 左右不对称 % | 直射均值 W/m² | 直射功率 W | 直射/成像 | 到像面 % | 被挡板挡 % |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| 1_lambertian | disc_lambertian | sensor_135 | ON | 3.0310e-03 | 3.1520e-03 | 2.6051e-06 | -0.0 | 0.0000e+00 | 0.0000e+00 | 0 | 27.1 | 0.00 |
| 2_na001 | disc_na001 | sensor_135 | ON | 6.4456e-05 | 6.5250e-05 | 2.3963e-08 | -0.0 | 0.0000e+00 | 0.0000e+00 | 0 | 70.9 | 0.00 |
| 3_dipole | disc_dipole | sensor_135 | ON | 3.0348e-03 | 3.4336e-03 | 2.6051e-06 | +11.3 | 0.0000e+00 | 0.0000e+00 | 0 | 27.1 | 0.00 |
| 4_dipole_ideal | disc_dipole_ideal | sensor_135 | ON | 3.0320e-03 | 5.7229e-03 | 2.6051e-06 | +106.5 | 0.0000e+00 | 0.0000e+00 | 0 | 27.1 | 0.00 |

说明：直射分量由 `straylight.py` 解析计算（只在遮挡屏关闭时有值）；成像分量由顺序追迹的蒙特卡洛给出。