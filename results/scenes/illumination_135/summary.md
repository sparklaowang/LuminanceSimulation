# 场景 `illumination_135` 运行汇总

```
场景 'illumination_135'  （configs）
  光谱      : 单色 550.0 nm
  镜头      : Cooke 三片式 50mm F/5（Cooke 40 degree field）
    EFL=50.0000 mm, F/#(∞)=5.0000, EPD=10.0000 mm, 前组通光半径=8.850 mm
    物距=300.000 mm -> 像距=51.6898 mm, m=-0.19036
  遮挡屏    : 2 块
    - annulus 'lens_mount': z=0 mm, 通光 r<8.85 mm, 外径 ∞ mm
    - tube 'hood': z∈[-18, 0] mm, 内半径 17 mm
  发光面    : 1 个
    - big_lambertian: rect 260×200 mm @ z=-300, L=1.0 W/(m²sr), 发光=朗伯
  接收体    : 2 个
    - sensor_135: z=像面(69.659) mm, 36×24 mm, bin=0.25 mm
    - sensor_center: z=像面(69.659) mm, 6×6 mm, bin=0.05 mm
  运行组合  : 1 组
    - illumination_full_frame: big_lambertian -> sensor_135
```

| 运行 | 发光面 | 接收体 | 遮挡屏 | 成像中心 W/m² | 成像峰值 W/m² | 成像功率 W | 左右不对称 % | 直射均值 W/m² | 直射功率 W | 直射/成像 | 到像面 % | 被挡板挡 % |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| illumination_full_frame | big_lambertian | sensor_135 | ON | 2.1628e-02 | 2.3214e-02 | 1.7900e-05 | -0.0 | 0.0000e+00 | 0.0000e+00 | 0 | 47.4 | 1.85 |

说明：直射分量由 `straylight.py` 解析计算（只在遮挡屏关闭时有值）；成像分量由顺序追迹的蒙特卡洛给出。