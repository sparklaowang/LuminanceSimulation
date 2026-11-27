"""通用场景运行器：读一份场景配置文件，跑其中所有 (发光面 -> 接收体) 组合并出图出表。

用法：
  conda run -n lenssim python scripts/07_run_scene.py --config configs/scene_disc_emission.yaml
  conda run -n lenssim python scripts/07_run_scene.py --config ... --check        # 只解析并打印
  conda run -n lenssim python scripts/07_run_scene.py --config ... --rays 2e6 --no-figures
  conda run -n lenssim python scripts/07_run_scene.py --config ... --set simulation.seed=7

产物写到 results/scenes/<场景名>/：
  resolved_scene.yaml   解析后的完整配置（含 auto 的实际取值，便于复现）
  summary.csv/.md       每次运行的照度/功率/挡板统计
  run_<label>.npz       该次运行的辐照度图（折射分量 + 直射分量）
  fig_<label>.png       该次运行的图
  fig_overview.png      所有运行的光斑/照度图总览
"""

from __future__ import annotations

import argparse
import copy
import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))

# Windows 下把输出重定向到文件时默认用 GBK，遇到 'Ø' 之类的字符会抛异常
for _stream in (sys.stdout, sys.stderr):
    try:
        _stream.reconfigure(encoding="utf-8", errors="replace")
    except Exception:  # noqa: BLE001
        pass

from _common import plt, savefig  # noqa: E402

from matplotlib.colors import LogNorm  # noqa: E402

from lenssim import analysis  # noqa: E402
from lenssim.scene import load_scene, scene_to_dict  # noqa: E402
from lenssim.simulate import run_monte_carlo  # noqa: E402
from lenssim.sources import PointSource  # noqa: E402
from lenssim.straylight import direct_irradiance  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]


# ----------------------------------------------------------------- 多进程
def _mc_worker(task: dict) -> dict:
    """子进程：跑一段光线并返回功率图 + 统计（父进程负责求和）。"""
    import numpy as _np

    from lenssim.scene import load_scene as _load

    scene = _load(task["config"], overrides=task.get("overrides") or None)
    run = scene.runs[task["run_index"]]
    sysm = scene.system_at_receiver(run["receiver"])
    det = scene.build_detector(run["receiver"])
    src = scene.build_source(run["source"], sysm)
    baffles = scene.baffles if run.get("baffles", True) else []
    od = abs(float(_np.asarray(src.position)[2])) if isinstance(src, PointSource) else abs(src.plane_z)
    mc = run_monte_carlo(
        sysm, src, scene.spectrum, det, int(task["n_rays"]),
        _np.random.default_rng(int(task["seed"])), od,
        wl_ref=float(scene.spectrum.centroid_nm), chunk=int(scene.simulation["chunk"]),
        inflate=float(scene.simulation["inflate"]), baffles=baffles,
        n_total=int(task["n_total"]),      # 全体总数，保证各进程权重加起来才是 1 份
        engine=str(task.get("engine", "auto")),
    )
    return {
        "power": det.power,
        "counts": det.counts,
        "power_sampled": mc.power_sampled,
        "power_detector": mc.power_detector,
        "n_alive": mc.n_alive,
        "n_rays": mc.n_rays,
        "blocked": mc.blocked,
        "blocked_baffle": mc.baffle_blocked,
    }


def _run_parallel(scene, run_index: int, workers: int) -> dict:
    """把总光线数拆给多个进程，再把功率图加起来。"""
    import concurrent.futures as cf

    n_total = int(scene.simulation["rays"])
    base = n_total // workers
    tasks = []
    for k in range(workers):
        n_k = base + (n_total - base * workers if k == workers - 1 else 0)
        if n_k <= 0:
            continue
        tasks.append({
            "config": str(scene.path),
            "overrides": scene.overrides,
            "run_index": run_index,
            "n_rays": n_k,
            "n_total": n_total,
            "engine": str(scene.simulation.get("engine", "auto")),
            "seed": int(scene.simulation["seed"]) + 1000 * k + 7 * run_index,
        })
    print(f"    并行: {len(tasks)} 个进程 × {base:,} 条 = {n_total:,} 条")
    out = {"power": None, "counts": None, "power_sampled": 0.0, "power_detector": 0.0,
           "n_alive": 0, "n_rays": 0, "blocked": {}, "blocked_baffle": {}}
    with cf.ProcessPoolExecutor(max_workers=len(tasks)) as ex:
        futs = [ex.submit(_mc_worker, t) for t in tasks]
        for i, fut in enumerate(cf.as_completed(futs), 1):
            r = fut.result()
            print(f"      子进程 {i}/{len(futs)} 完成（{r['n_rays']:,} 条）")
            if out["power"] is None:
                out["power"] = r["power"].copy()
                out["counts"] = r["counts"].copy()
            else:
                out["power"] += r["power"]
                out["counts"] += r["counts"]
            out["power_sampled"] += r["power_sampled"]
            out["power_detector"] += r["power_detector"]
            out["n_alive"] += r["n_alive"]
            out["n_rays"] += r["n_rays"]
            for key in ("blocked", "blocked_baffle"):
                for k2, v2 in r[key].items():
                    out[key][k2] = out[key].get(k2, 0) + v2
    return out


def _parse_overrides(items: list[str]) -> dict:
    """把 --set a.b=1 解析成嵌套字典。"""
    out: dict = {}
    for it in items or []:
        if "=" not in it:
            raise SystemExit(f"--set 需要 key=value 形式，收到: {it}")
        key, val = it.split("=", 1)
        node = out
        parts = key.split(".")
        for p in parts[:-1]:
            node = node.setdefault(p, {})
        try:
            parsed = json.loads(val)
        except Exception:  # noqa: BLE001
            parsed = val
        node[parts[-1]] = parsed
    return out


def _lens_badge(scene) -> str:
    """一行镜头指纹：名字 + EFL/EPD/前组口径（免得图上看不出用的是哪颗镜头）。"""
    pd = scene.system.paraxial_data(float(scene.spectrum.centroid_nm),
                                    scene._object_distance())
    name = str(scene.system.name).split("（")[0].strip()
    return (f"{name} · EFL={pd['efl']:.3f} mm · EPD(∞)={pd['epd_inf']:.3f} mm · "
            f"前组口径 r={float(scene.system.surfaces[0].semi_aperture):.2f} mm")


def _robust_peak(E: np.ndarray) -> float:
    """峰值照度用 3x3 平滑后的最大值，避免单像元的统计噪声冒充峰值。"""
    from scipy.ndimage import uniform_filter

    if E.size < 9:
        return float(E.max())
    return float(uniform_filter(E, size=3).max())


def _asymmetry(E: np.ndarray, xs: np.ndarray) -> float:
    """左右不对称度：(右半均值 − 左半均值) / (两半均值)，%。用于看非旋转对称光源。"""
    if E.size == 0:
        return 0.0
    left = E[:, xs < 0]
    right = E[:, xs > 0]
    if left.size == 0 or right.size == 0:
        return 0.0
    m = 0.5 * (left.mean() + right.mean())
    return float((right.mean() - left.mean()) / m * 100.0) if m > 0 else 0.0


def _center_value(E: np.ndarray, xs: np.ndarray, ys: np.ndarray, r: float | None = None) -> float:
    """中心照度：取半径 r 的圆域平均；r 缺省按接收体尺寸自适应（10% 半宽，限 0.05..1.5 mm）。"""
    if r is None:
        half = 0.5 * min(xs[-1] - xs[0], ys[-1] - ys[0])
        r = float(np.clip(0.1 * half, 0.05, 1.5))
    X, Y = np.meshgrid(xs, ys)
    m = np.hypot(X, Y) <= r
    if not np.any(m):
        return float(E.max())
    return float(E[m].mean())


def _profile(det, z=None):
    xs, E = det.center_row()
    return xs, E


def _run_once(scene, run, rng=None, mc_data: dict | None = None) -> dict:
    """跑一次 (source -> receiver)，返回指标字典。

    mc_data 给定时（多进程已算好的功率图）直接复用，不再重复追迹。
    """
    sysm = scene.system_at_receiver(run["receiver"])
    det = scene.build_detector(run["receiver"])
    src = scene.build_source(run["source"], sysm)
    baffles = scene.baffles if run.get("baffles", True) else []
    sim = scene.simulation
    wl = float(scene.spectrum.centroid_nm)
    od = abs(float(np.asarray(src.position)[2])) if isinstance(src, PointSource) else abs(src.plane_z)

    if mc_data is None:
        mc = run_monte_carlo(
            sysm, src, scene.spectrum, det, int(sim["rays"]), rng, od,
            wl_ref=wl, chunk=int(sim["chunk"]), inflate=float(sim["inflate"]),
            baffles=baffles, engine=str(sim.get("engine", "auto")),
        )
        stats = dict(power_sampled=mc.power_sampled, power_detector=mc.power_detector,
                     n_alive=mc.n_alive, n_rays=mc.n_rays,
                     blocked=mc.blocked, blocked_baffle=mc.baffle_blocked)
    else:
        det.power = np.array(mc_data["power"], dtype=float)
        det.counts = np.array(mc_data["counts"], dtype=float)
        stats = {k: mc_data[k] for k in ("power_sampled", "power_detector", "n_alive",
                                         "n_rays", "blocked", "blocked_baffle")}

    E_img = det.irradiance()
    xs, ys = det.centers_x, det.centers_y
    e_center = _center_value(E_img, xs, ys)
    e_peak = _robust_peak(E_img)
    p_img = float(det.total_power())

    E_dir = np.zeros_like(E_img)
    p_dir = 0.0
    direct = {"E": E_dir, "power": 0.0, "samples": 0}
    if bool(sim.get("direct_light", True)) and not isinstance(src, PointSource):
        # 直射分量是解析积分，代价 ~ 像元数×样本数；像元很多时自动降样本数
        n_s = int(np.clip(3.0e7 / max(det.power.size, 1), 40, int(sim.get("direct_samples", 300))))
        direct = direct_irradiance(sysm, det, src, baffle=False, n_samples=n_s,
                                  rng=np.random.default_rng(int(sim["seed"]) + 1), baffles=baffles)
        E_dir = direct["E"]
        p_dir = float(direct["power"])

    return {
        "label": run["label"],
        "source": run["source"],
        "receiver": run["receiver"],
        "baffles": bool(run.get("baffles", True)),
        "detector": det,
        "system": sysm,
        "source_obj": src,
        "E_image": E_img,
        "E_direct": E_dir,
        "e_center": e_center,
        "e_peak": e_peak,
        "p_image": p_img,
        "e_direct_center": _center_value(E_dir, xs, ys) if E_dir.any() else 0.0,
        "e_direct_mean": float(E_dir.mean()),
        "p_direct": p_dir,
        "p_total": p_img + p_dir,
        "asymmetry_pct": _asymmetry(E_img, xs),
        "rays": int(sim["rays"]),
        "alive_pct": 100.0 * stats["n_alive"] / max(stats["n_rays"], 1),
        "on_detector_pct": 100.0 * stats["power_detector"] / stats["power_sampled"]
        if stats["power_sampled"] else 0.0,
        "blocked_surface": stats["blocked"],
        "blocked_baffle": {scene.baffles[k].name if k < len(scene.baffles) else str(k): v
                           for k, v in stats["blocked_baffle"].items()},
        "sample_radius_mm": float(getattr(src, "domain_radius", 0.0) or 0.0),
        "direct_samples": int(direct.get("samples", 0)),
    }


def _figure_run(scene, rec: dict, out_dir: Path) -> Path | None:
    det = rec["detector"]
    xs, ys = det.centers_x, det.centers_y
    extent = [xs[0], xs[-1], ys[0], ys[-1]]
    E_img, E_dir = rec["E_image"], rec["E_direct"]
    vmax = max(float(E_img.max()), float(E_dir.max()), 1e-30)

    n_panel = 3
    fig, axes = plt.subplots(1, n_panel, figsize=(16, 4.4), layout="constrained")
    # 平滑照明时动态范围很小，用线性色标（按分位数裁剪）才能看出细微结构
    pos = E_img[E_img > 0]
    p5, p95 = (np.percentile(pos, 5), np.percentile(pos, 95)) if pos.size else (0.0, 1.0)
    if p95 <= 3.0 * max(p5, 1e-30):
        img_kw = dict(cmap="inferno", vmin=p5, vmax=max(p95, 1e-30))
        cbar_label = "W/m²（线性）"
    else:
        img_kw = dict(cmap="inferno",
                      norm=LogNorm(vmin=max(float(E_img.max()) * 1e-3, 1e-30),
                                   vmax=max(float(E_img.max()), 1e-30)))
        cbar_label = "W/m²（log）"
    im = axes[0].imshow(E_img, origin="lower", extent=extent, **img_kw)
    axes[0].set_title(f"成像分量（经镜头）\n中心 {rec['e_center']:.3e} W/m²，总功率 {rec['p_image']:.2e} W",
                      fontsize=9)
    fig.colorbar(im, ax=axes[0], fraction=0.046, label=cbar_label)

    if E_dir.any():
        im = axes[1].imshow(E_dir, origin="lower", extent=extent, cmap="magma",
                            norm=LogNorm(vmin=max(vmax * 1e-4, 1e-30), vmax=vmax))
        axes[1].set_title(f"直射杂光（绕过镜头）\n均值 {rec['e_direct_mean']:.3e} W/m²，"
                          f"总功率 {rec['p_direct']:.2e} W", fontsize=9)
        fig.colorbar(im, ax=axes[1], fraction=0.046, label="W/m²")
    else:
        axes[1].text(0.5, 0.5, "直射分量 = 0\n（遮挡屏挡住了所有未经镜头的路径，\n或光源为点光源）",
                     ha="center", va="center", fontsize=10)
        axes[1].set_title("直射杂光", fontsize=9)
        axes[1].set_xticks([])
        axes[1].set_yticks([])

    px, Ei = det.center_row()
    axes[2].plot(px, Ei, lw=1.3, label="成像分量")
    if E_dir.any():
        axes[2].plot(px, E_dir[len(E_dir) // 2], lw=1.0, ls="--", label="直射分量")
    axes[2].set_yscale("log")
    axes[2].set_xlabel("像面 x (mm)")
    axes[2].set_ylabel("W/m²")
    axes[2].set_title("过中心的行剖面", fontsize=9)
    axes[2].grid(alpha=0.3, which="both")
    axes[2].legend(fontsize=8)

    flag = "遮挡屏 ON" if rec["baffles"] else "遮挡屏 OFF"
    z_recv = float(rec["system"].z[-1])
    fig.suptitle(f"{scene.name} | {rec['label']} | {rec['source']} -> {rec['receiver']} | {flag}\n"
                 f"镜头：{_lens_badge(scene)} | 接收面 z={z_recv:.3f} mm", fontsize=10)
    out = out_dir / f"fig_{rec['label']}.png"
    fig.savefig(out)
    plt.close(fig)
    return out


def _figure_overview(scene, recs: list[dict], out_dir: Path) -> Path | None:
    n = len(recs)
    if n == 0:
        return None
    cols = min(3, n)
    rows = int(np.ceil(n / cols))
    fig, axes = plt.subplots(rows, cols, figsize=(5.2 * cols, 4.0 * rows), layout="constrained",
                             squeeze=False)
    for ax in axes.ravel():
        ax.axis("off")
    for ax, rec in zip(axes.ravel(), recs):
        det = rec["detector"]
        xs, ys = det.centers_x, det.centers_y
        v = float(rec["E_image"].max())
        ax.axis("on")
        ax.imshow(rec["E_image"], origin="lower", cmap="inferno",
                  extent=[xs[0], xs[-1], ys[0], ys[-1]],
                  norm=LogNorm(vmin=max(v * 1e-3, 1e-30), vmax=max(v, 1e-30)))
        ax.set_title(f"{rec['label']}\n峰值 {v:.2e} W/m²", fontsize=8)
        ax.set_xlabel("x (mm)", fontsize=8)
        ax.set_ylabel("y (mm)", fontsize=8)
        ax.tick_params(labelsize=7)
    fig.suptitle(f"场景 '{scene.name}'：成像分量总览\n镜头：{_lens_badge(scene)}", fontsize=10)
    out = out_dir / "fig_overview.png"
    fig.savefig(out)
    plt.close(fig)
    return out


def _write_summary(scene, recs: list[dict], out_dir: Path) -> tuple[Path, Path]:
    head = ["运行", "发光面", "接收体", "遮挡屏", "成像中心 W/m²", "成像峰值 W/m²",
            "成像功率 W", "左右不对称 %", "直射均值 W/m²", "直射功率 W", "直射/成像",
            "到像面 %", "被挡板挡 %"]
    rows = []
    for r in recs:
        ratio = (r["p_direct"] / r["p_image"]) if r["p_image"] > 0 else float("inf")
        blocked_frac = 100.0 * sum(r["blocked_baffle"].values()) / max(r["rays"], 1)
        rows.append([
            r["label"], r["source"], r["receiver"], "ON" if r["baffles"] else "OFF",
            f"{r['e_center']:.4e}", f"{r['e_peak']:.4e}", f"{r['p_image']:.4e}",
            f"{r['asymmetry_pct']:+.1f}",
            f"{r['e_direct_mean']:.4e}", f"{r['p_direct']:.4e}",
            ("—" if not np.isfinite(ratio) else f"{ratio:.3g}"),
            f"{r['on_detector_pct']:.1f}", f"{blocked_frac:.2f}",
        ])

    csv_path = out_dir / "summary.csv"
    with open(csv_path, "w", encoding="utf-8") as fh:
        fh.write(",".join(head) + "\n")
        for row in rows:
            fh.write(",".join(str(c) for c in row) + "\n")

    md = [f"# 场景 `{scene.name}` 运行汇总\n",
              f"**镜头**：{_lens_badge(scene)}",
              f"**接收面**：" + "、".join(
                  f"{k} @ z={float(scene.system_at_receiver(k).z[-1]):.3f} mm" for k in scene.receivers),
              "", "```", scene.describe(), "```\n"]
    md.append("| " + " | ".join(head) + " |")
    md.append("|" + "---|" * len(head))
    for row in rows:
        md.append("| " + " | ".join(str(c) for c in row) + " |")
    md.append("")
    md.append("说明：直射分量由 `straylight.py` 解析计算（只在遮挡屏关闭时有值）；"
              "成像分量由顺序追迹的蒙特卡洛给出。")
    md_path = out_dir / "summary.md"
    md_path.write_text("\n".join(md), encoding="utf-8")
    return csv_path, md_path


def main() -> int:
    p = argparse.ArgumentParser(description="按场景配置文件运行照度仿真")
    p.add_argument("--config", required=True, help="场景配置文件（.yaml 或 .json）")
    p.add_argument("--rays", type=float, default=None, help="覆盖 simulation.rays")
    p.add_argument("--seed", type=int, default=None, help="覆盖 simulation.seed")
    p.add_argument("--set", action="append", default=[], help="临时覆盖配置，如 --set lens.scale=2")
    p.add_argument("--out", default=None, help="输出目录（默认 results/scenes/<name>）")
    p.add_argument("--check", action="store_true", help="只解析并打印场景，不仿真")
    p.add_argument("--workers", type=int, default=1,
                   help="多进程并行数（0 = 用 cpu_count-2）；大光线数时强烈建议")
    p.add_argument("--no-figures", action="store_true", help="不出图，只写数据与汇总")
    args = p.parse_args()

    overrides = _parse_overrides(args.set)
    if args.rays is not None:
        overrides.setdefault("simulation", {})["rays"] = args.rays
    if args.seed is not None:
        overrides.setdefault("simulation", {})["seed"] = args.seed

    scene = load_scene(args.config, overrides=overrides or None)
    print("=" * 92)
    print(scene.describe())
    print("=" * 92)

    out_dir = Path(args.out) if args.out else ROOT / "results" / "scenes" / scene.name
    out_dir.mkdir(parents=True, exist_ok=True)
    from lenssim.scene import _dump_dict  # 复用同一套序列化（yaml 优先）

    _dump_dict(scene_to_dict(scene), out_dir / "resolved_scene.yaml")
    print(f"已写出解析后的场景: {out_dir / 'resolved_scene.yaml'}")

    if args.check:
        return 0

    recs: list[dict] = []
    n_workers = args.workers
    if n_workers == 0:
        import os

        n_workers = max(1, (os.cpu_count() or 2) - 2)
    for idx, run in enumerate(scene.runs):
        print(f"\n>>> {run['label']}: {run['source']} -> {run['receiver']}"
              f"（遮挡屏 {'ON' if run.get('baffles', True) else 'OFF'}）")
        rng = np.random.default_rng(int(scene.simulation["seed"]))
        if n_workers > 1:
            rec = _run_once(scene, run, rng, mc_data=_run_parallel(scene, idx, n_workers))
        else:
            rec = _run_once(scene, run, rng)
        det = rec["detector"]
        np.savez(
            out_dir / f"run_{rec['label']}.npz",
            edges_x=det.edges_x, edges_y=det.edges_y,
            irradiance_image_W_per_m2=rec["E_image"],
            irradiance_direct_W_per_m2=rec["E_direct"],
            counts=det.counts,
        )
        print(f"    成像: 中心 {rec['e_center']:.4e} W/m², 峰值 {rec['e_peak']:.4e}, "
              f"功率 {rec['p_image']:.3e} W"
              f"（{rec['on_detector_pct']:.1f}% 的抽样功率落在接收体上）")
        if rec["p_direct"] > 0:
            print(f"    直射: 均值 {rec['e_direct_mean']:.4e} W/m², 功率 {rec['p_direct']:.3e} W, "
                  f"直射/成像 = {rec['p_direct'] / max(rec['p_image'], 1e-30):.2f}×")
        if rec["blocked_baffle"]:
            print(f"    被遮挡屏拦截: {rec['blocked_baffle']}")
        if not args.no_figures:
            f = _figure_run(scene, rec, out_dir)
            print(f"    图已保存: {f.name}")
        recs.append(rec)

    csv_path, md_path = _write_summary(scene, recs, out_dir)
    if not args.no_figures:
        ov = _figure_overview(scene, recs, out_dir)
        if ov:
            print(f"\n总览图: {ov}")
    print(f"汇总表: {csv_path.name} / {md_path.name}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())