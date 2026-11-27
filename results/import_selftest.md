# 外部模型导入自检（`scripts/12_import_lens.py --selftest`）

| 用例 | 结果 | 细节 |
|---|---|---|
| 往返：JSON -> zmx -> LensSystem | PASS | PASS 逐面 max\|Δ\| = 2.31e-10 mm (≤1e-8)<br>PASS ΔEFL = 3.27e-11% (≤1e-9)<br>PASS 光阑面 = 3<br>PASS 物距 = 300.000000 mm |
| 往返：JSON -> seq -> LensSystem | PASS | PASS 逐面 max\|Δ\| = 1.99e-12 mm (≤1e-8)<br>PASS ΔEFL = 0.00e+00% (≤1e-9)<br>PASS 光阑面 = 3<br>PASS 物距 = 300.000000 mm |
| Zemax 写法兼容：注释行 / 目录前缀玻璃 / STOP 写在 SURF 行 / 只有 ENPD | PASS | PASS 面数 = 2 个镜面 + 像面<br>PASS 'SCHOTT SK16' -> 'SK16'<br>PASS 记录玻璃名归一<br>PASS STOP 写在 SURF 4 之前的第 1 面<br>PASS 仅凭 ENPD 反解出 EPD = 10.000000 mm<br>PASS SURF 0 的 DISZ 当成物距 |
| CODE V 写法兼容：显式面号区间 / 自动补像面 | PASS | PASS 面数 = 3（补了像面）<br>PASS RDY 区间赋值 40 / -40<br>PASS 像距 = 50.000000 mm<br>PASS STO 落在第 0 面<br>PASS EFL = 32.7513 mm（biconvex 40/40, n≈1.62） |
| 单位换算：UNIT INCH / DIM IN | PASS | PASS 12 in -> 304.8000 mm<br>PASS R=1/0.1 in -> 254.0000 mm<br>PASS R=0.5 in -> 12.7000 mm<br>PASS 像距 -> 2.5400 mm |
| 不支持的面型：非球面/倾斜报错，strict=False 时降级并记录 | PASS | PASS 非球面被拒绝: Zemax 第 1 面 是偶次非球面，本项目只支持旋转对称的球面/平面（可传 stric…<br>PASS strict=False 时保留球面曲率并继续<br>PASS 记录 2 条近似<br>PASS 坐标断点（倾斜）被拒绝<br>PASS 缺失文件时抛 FileNotFoundError（不当成模型解析失败）<br>PASS 二进制 .len 给出明确提示: lenssim_binary.len 看起来是二进制文件（.len 是 CODE… |
| 场景接入：configs 风格 YAML 里直接写 .zmx | PASS | PASS 场景里 EFL = 49.999982 mm<br>PASS 近轴像距 = 51.933277 mm<br>PASS 场景保留了导入体检信息 |

**总结果：全部通过**
