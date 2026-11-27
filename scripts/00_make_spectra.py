"""生成两个示例功率谱（SPD）CSV，供 --spectrum file:... 使用。

  data/spectra/illuminant_A_2856K.csv   近似标准光源 A（2856 K 黑体，400-700 nm 步长 5 nm）
  data/spectra/F_d_C_lines.csv          三线光谱 F/d/C（486.13/587.56/656.27 nm 等权）

真实光谱（D65、LED、荧光灯、相机滤镜后的光谱…）只要两列 `波长(nm), 相对功率` 即可直接放进来。

运行：conda run -n lenssim python scripts/00_make_spectra.py
"""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from lenssim.spectrum import Spectrum  # noqa: E402


def write_csv(path: Path, spec: Spectrum, header: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", encoding="utf-8") as fh:
        fh.write(f"# {header}\n")
        fh.write("# wavelength_nm, relative_power\n")
        peak = float(np.max(spec.weights))
        for wl, w in zip(spec.wls_nm, spec.weights):
            fh.write(f"{wl:.2f},{w / peak:.6f}\n")
    print(f"  写出 {path.relative_to(ROOT)}  （{spec.wls_nm.size} 个波长，{spec.describe()}）")


def main() -> int:
    print("生成示例光谱：")
    write_csv(
        ROOT / "data" / "spectra" / "illuminant_A_2856K.csv",
        Spectrum.planck(2856.0, wl_range=(400.0, 700.0), n=61),
        "Illuminant A 近似：2856 K 黑体辐射（相对功率已归一化到峰值 1）",
    )
    write_csv(
        ROOT / "data" / "spectra" / "F_d_C_lines.csv",
        Spectrum.fdc(),
        "F/d/C 三条谱线（等能权重）",
    )

    # 顺手验证：从文件读回来的光谱与内存中的一致
    back = Spectrum.from_file(ROOT / "data" / "spectra" / "F_d_C_lines.csv")
    ok = np.allclose(back.wls_nm, Spectrum.fdc().wls_nm) and np.allclose(
        back.weights, Spectrum.fdc().weights, atol=1e-6
    )
    print(f"  回读校验：{'PASS' if ok else 'FAIL'}")
    return 0 if ok else 1


if __name__ == "__main__":
    raise SystemExit(main())