"""场景配置文件：把「发光面 / 镜头 / 遮挡屏 / 接收体」声明化。

一份场景文件（YAML 或 JSON）描述一次仿真所需的全部几何与光源参数，
`load_scene()` 负责校验、解析 `auto` 值、构建 LensSystem / 光源 / 探测器 / 挡板。

坐标约定（全程 mm、波长 nm）：
  * 第一个透镜面的顶点在 z = 0，光沿 +z；
  * 发光面在 z < 0（一般 z = -物距），接收体在 z > 0（一般 z = 像面）；
  * 挡板的 z / z_start / z_end 同样是"相对首面顶点"的绝对坐标。

最小示例见 configs/scene_disc_emission.yaml，字段说明见 README「场景配置文件」一节。
"""

from __future__ import annotations

import copy
import json
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np

from .baffle import Baffle, build_baffle
from .detector import Detector
from .sources import LambertianSource, PointSource
from .spectrum import Spectrum
from .system import LensSystem, Surface

_EMPTY = object()


# ---------------------------------------------------------------------- 读文件
def _load_dict(path: Path) -> dict:
    text = path.read_text(encoding="utf-8")
    if path.suffix.lower() in (".yaml", ".yml"):
        try:
            import yaml  # type: ignore
        except Exception as exc:  # pragma: no cover
            raise RuntimeError(
                f"读取 {path.name} 需要 PyYAML（conda install pyyaml 或 pip install pyyaml）；"
                "也可以把场景文件写成 .json"
            ) from exc
        data = yaml.safe_load(text)
    else:
        data = json.loads(text)
    if not isinstance(data, dict):
        raise ValueError(f"{path.name}: 顶层必须是一个映射（dict）")
    return data


def _dump_dict(d: dict, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    if path.suffix.lower() in (".yaml", ".yml"):
        try:
            import yaml  # type: ignore

            path.write_text(yaml.safe_dump(d, allow_unicode=True, sort_keys=False), encoding="utf-8")
            return
        except Exception:  # pragma: no cover
            pass
    path.write_text(json.dumps(d, ensure_ascii=False, indent=2, default=float), encoding="utf-8")


# ---------------------------------------------------------------------- 场景
@dataclass
class Scene:
    """解析后的场景：几何/光源/接收体都已构建成对象。"""

    name: str
    root: Path
    raw: dict
    spectrum: Spectrum
    system: LensSystem
    baffles: list[Baffle]
    sources: dict[str, dict]
    receivers: dict[str, dict]
    runs: list[dict]
    simulation: dict
    focus_info: dict = field(default_factory=dict)
    path: Path | None = None
    overrides: dict | None = None

    # ------------------------------------------------------------------ 展示
    def describe(self) -> str:
        pd = self.system.paraxial_data(self.spectrum.centroid_nm, self._object_distance())
        lines = [
            f"场景 '{self.name}'  （{self.root.name}）",
            f"  光谱      : {self.spectrum.describe()}",
            f"  镜头      : {self.system.name}",
            f"    EFL={pd['efl']:.4f} mm, F/#(∞)={pd['f_number_inf']:.4f}, "
            f"EPD={pd['epd_inf']:.4f} mm, 前组通光半径={self.system.surfaces[0].semi_aperture:.3f} mm",
            f"    物距={self._object_distance():.3f} mm -> 像距={self.system.image_distance:.4f} mm, "
            f"m={pd['magnification']:.5f}",
            f"  遮挡屏    : {len(self.baffles)} 块",
        ]
        for b in self.baffles:
            lines.append(f"    - {b.describe()}")
        lines.append(f"  发光面    : {len(self.sources)} 个")
        for k, v in self.sources.items():
            lines.append(f"    - {k}: {_describe_source(v)}")
        lines.append(f"  接收体    : {len(self.receivers)} 个")
        for k, v in self.receivers.items():
            lines.append(f"    - {k}: {_describe_receiver(v, self.system)}")
            z = v.get("z", "auto")
            if not (isinstance(z, str) and z.strip().lower() == "auto"):
                eff = float(z) - float(self.system.z[-2])
                if abs(eff - self.system.image_distance) > 1e-9:
                    lines.append(f"      ↳ 该接收体把像面从 z={self.system.z[-1]:.3f} 移到 "
                                 f"z={float(z):.3f} mm（等效像距 {eff:.4f} mm，"
                                 f"处方原值 {self.system.image_distance:.4f} mm）")
        lines.append(f"  运行组合  : {len(self.runs)} 组")
        for r in self.runs:
            flag = "" if r.get("baffles", True) else "  [关掉遮挡屏]"
            lines.append(f"    - {r['label']}: {r['source']} -> {r['receiver']}{flag}")
        return "\n".join(lines)

    def _object_distance(self) -> float:
        return float(self.raw.get("focus", {}).get("object_distance", self.focus_info.get("object_distance", 300.0)))

    # ------------------------------------------------------------------ 构建
    def build_detector(self, receiver: str) -> Detector:
        spec = self.receivers[receiver]
        return _build_detector(spec, self.system)

    def system_at_receiver(self, receiver: str) -> LensSystem:
        """接收体位置可覆盖镜头像面：返回该接收体对应的系统副本。"""
        spec = self.receivers[receiver]
        z = spec.get("z", "auto")
        sysm = self.system
        if isinstance(z, str) and z.strip().lower() == "auto":
            return sysm
        z = float(z)
        if abs(z - float(sysm.z[-1])) < 1e-9:
            return sysm
        out = sysm.copy()
        out.image_distance = z - float(sysm.z[-2])
        return out

    def build_source(self, name: str, system: LensSystem | None = None):
        spec = dict(self.sources[name])
        sysm = system or self.system
        od = self._object_distance()
        kind = str(spec.get("type", "disc")).lower()
        z = spec.get("z", -od)
        z = -od if (isinstance(z, str) and str(z).lower() == "auto") else float(z)

        if kind == "point":
            return PointSource(position=(float(spec.get("x", 0.0)), float(spec.get("y", 0.0)), z),
                               intensity=float(spec.get("intensity", 1.0)))

        emission = spec.get("emission", "lambertian")
        na = None
        domain = None
        pattern = None
        pattern_k = 0.0
        pattern_expr = None
        if isinstance(emission, dict):
            na = emission.get("na")
            domain = emission.get("domain_radius", "auto")
            pattern = emission.get("pattern")
            pattern_k = float(emission.get("k", 0.0))
            pattern_expr = emission.get("expr")
        # 也允许把 domain_radius 写在 source 顶层
        if spec.get("domain_radius") is not None:
            domain = spec["domain_radius"]
        radiance = float(spec.get("radiance", 1.0))
        shape = "rect" if kind in ("rect", "rectangle") else "disc"
        kw = dict(
            plane_z=z,
            radiance=radiance,
            shape=shape,
        )
        if shape == "rect":
            size = spec.get("size", [spec.get("width", 100.0), spec.get("height", 100.0)])
            kw["size"] = (float(size[0]), float(size[1]))
        else:
            kw["diameter"] = float(spec.get("diameter", 150.0))
        if na is not None:
            kw["emission_na"] = float(na)
            if domain is None or (isinstance(domain, str) and domain.lower() == "auto"):
                u = float(np.arcsin(np.clip(float(na), 1e-6, 1.0)))
                _, r_ep = sysm.entrance_pupil(self.spectrum.centroid_nm, abs(z))
                kw["domain_radius"] = float(abs(z) * np.tan(u) + r_ep * 1.05)
            else:
                kw["domain_radius"] = float(domain)
        elif domain is not None:
            # 朗伯/角向分布也可以显式限定抽样域（只为统计效率；域外光线进不了镜头）
            if not (isinstance(domain, str) and domain.lower() == "auto"):
                kw["domain_radius"] = float(domain)
        if pattern is not None or pattern_expr is not None:
            kw["pattern"] = pattern
            kw["pattern_k"] = pattern_k
            kw["pattern_expr"] = pattern_expr
        return LambertianSource(**kw)


def _describe_source(spec: dict) -> str:
    kind = str(spec.get("type", "disc")).lower()
    if kind == "point":
        return (f"点光源 I={spec.get('intensity', 1.0)} W/sr @ z={spec.get('z', 'auto')}")
    size = (f"Ø{spec.get('diameter', 150.0)} mm" if kind != "rect"
            else f"{spec.get('size', ['?', '?'])[0]}×{spec.get('size', ['?', '?'])[1]} mm")
    em = spec.get("emission", "lambertian")
    if em == "lambertian":
        em_s = "朗伯"
    elif isinstance(em, dict) and em.get("na") is not None:
        em_s = f"NA={em.get('na')}"
    elif isinstance(em, dict) and (em.get("pattern") or em.get("expr")):
        em_s = f"角向分布 {em.get('pattern') or em.get('expr')} (k={em.get('k', 0)})"
    else:
        em_s = str(em)
    dom = spec.get("domain_radius")
    dom_s = f", 抽样域半径={dom}" if dom is not None else ""
    return (f"{kind} {size} @ z={spec.get('z', 'auto')}, L={spec.get('radiance', 1.0)} W/(m²sr), "
            f"发光={em_s}{dom_s}")


def _describe_receiver(spec: dict, system: LensSystem) -> str:
    z = spec.get("z", "auto")
    z_s = f"像面({system.z[-1]:.3f})" if isinstance(z, str) else f"{float(z):.3f}"
    size = spec.get("size")
    if size:
        return f"z={z_s} mm, {size[0]}×{size[1]} mm, bin={spec.get('bin', 0.25)} mm"
    hw = spec.get("half_width")
    return f"z={z_s} mm, ±{hw} mm, bin={spec.get('bin', 0.05)} mm"


def _build_detector(spec: dict, system: LensSystem) -> Detector:
    hw = spec.get("half_width")
    if hw is not None:
        hw = float(hw)
        xl, yl = (-hw, hw), (-hw, hw)
    else:
        size = spec.get("size", [36.0, 24.0])
        w, h = float(size[0]), float(size[1])
        cx, cy = spec.get("center", [0.0, 0.0])
        xl = (float(cx) - w / 2.0, float(cx) + w / 2.0)
        yl = (float(cy) - h / 2.0, float(cy) + h / 2.0)
    return Detector(x_limits=xl, y_limits=yl, bin_size=float(spec.get("bin", 0.25)))


# ---------------------------------------------------------------------- 镜头
def _build_system(spec: dict, root: Path) -> tuple[LensSystem, dict]:
    import_opts = dict(spec.get("import", {}) or {})
    if "prescription" in spec:
        p = Path(str(spec["prescription"]))
        if not p.is_absolute():
            p = (root / p)
        if not p.exists():
            p = Path(__file__).resolve().parents[2] / str(spec["prescription"])
        # .json / .zmx / .seq 按后缀自动分派（见 lenssim.fileio）
        system = LensSystem.from_file(
            p,
            strict=bool(import_opts.get("strict", True)),
            glass_map=import_opts.get("glass_map"),
        )
    elif "surfaces" in spec:
        surfs = [Surface.from_dict(s) for s in spec["surfaces"]]
        if not surfs[-1].is_image:
            surfs.append(Surface(radius=None, thickness=0.0, glass="air", is_image=True))
        system = LensSystem(surfs, name=spec.get("name", "inline"))
    else:
        raise ValueError("lens 段需要 'prescription'（处方文件）或 'surfaces'（面表）")

    scale = float(spec.get("scale", 1.0))
    if abs(scale - 1.0) > 1e-12:
        for s in system.surfaces:
            if not s.is_plane:
                s.radius = float(s.radius) * scale
            s.thickness = float(s.thickness) * scale
            s.semi_aperture = float(s.semi_aperture) * scale
        system._z = np.concatenate(([0.0], np.cumsum([s.thickness for s in system.surfaces[:-1]])))

    info = {"scale": scale}
    if system.meta.get("import"):
        info["import"] = system.meta["import"]

    # 口径：physical diameter 或 无限远共轭 EPD
    stop = dict(spec.get("stop", {}) or {})
    if "diameter" in stop:
        system.set_stop_semi_aperture(0.5 * float(stop["diameter"]) * scale)
        info["stop_diameter"] = float(stop["diameter"]) * scale
    elif "epd" in stop:
        si = system.stop_index
        ys_y, _, _ = system.paraxial_ray(550.0, 1.0, 0.0, None)
        r = 0.5 * float(stop["epd"]) * scale * abs(ys_y[si])
        system.set_stop_semi_aperture(r)
        info["stop_epd"] = float(stop["epd"]) * scale

    # 对焦
    focus = dict(spec.get("focus", {}) or {})
    od = float(focus.get("object_distance", 300.0)) * scale
    info["object_distance"] = od
    if focus.get("image_distance") is not None:
        system.image_distance = float(focus["image_distance"]) * scale
        info["mode"] = "explicit"
    else:
        mode = str(focus.get("mode", "geometric_best")).lower()
        info["mode"] = mode
        if mode in ("none", "design", "infinity"):
            pass
        elif mode == "paraxial":
            system.image_distance = system.paraxial_image_distance(550.0, od)
        elif mode in ("geometric_best", "geometric", "best"):
            info.update(system.solve_image_distance(550.0, od))
        elif mode in ("diffraction_best", "diffraction", "strehl"):
            from . import diffraction

            t_best, table = diffraction.focus_scan(system, 550.0, od, system.image_distance,
                                                   half_range=1.5, n_steps=11, n_pupil=40)
            system.image_distance = float(t_best)
            info["strehl_scan"] = table
        else:
            raise ValueError(f"未知 focus.mode: {mode}（可选 none/paraxial/geometric_best/diffraction_best）")
    info["image_distance"] = system.image_distance
    return system, info


# ---------------------------------------------------------------------- 入口
def load_scene(path: str | Path, *, overrides: dict | None = None) -> Scene:
    """读取场景文件并解析成可直接运行的 Scene。"""
    path = Path(path).resolve()
    root = path.parent
    raw = _load_dict(path)
    if overrides:
        raw = _merge(copy.deepcopy(raw), overrides)

    spec = dict(raw.get("lens", {}) or {})
    system, focus_info = _build_system(spec, root)

    image_z = float(system.z[-1])
    front_ap = float(system.surfaces[0].semi_aperture)
    baffles = [build_baffle(b, front_aperture=front_ap, image_z=image_z)
               for b in (raw.get("baffles") or [])]

    sources = {str(s.get("name", f"source{i}")): s
               for i, s in enumerate(raw.get("sources") or [])}
    receivers = {str(r.get("name", f"receiver{i}")): r
                 for i, r in enumerate(raw.get("receivers") or [])}
    if not sources:
        raise ValueError("场景至少要有一个 sources 条目")
    if not receivers:
        raise ValueError("场景至少要有一个 receivers 条目")

    runs_raw = raw.get("runs")
    if runs_raw:
        runs = []
        for i, r in enumerate(runs_raw):
            if isinstance(r, str):
                s, rec = r.split("->") if "->" in r else r.split(",")
                runs.append({"source": s.strip(), "receiver": rec.strip(),
                             "baffles": True, "label": f"run{i}"})
            else:
                runs.append({
                    "source": str(r["source"]),
                    "receiver": str(r["receiver"]),
                    "baffles": bool(r.get("baffles", True)),
                    "label": str(r.get("label", f"{r['source']}__{r['receiver']}")),
                })
    else:
        runs = [{"source": s, "receiver": r, "baffles": True, "label": f"{s}__{r}"}
                for s in sources for r in receivers]
    for r in runs:
        if r["source"] not in sources:
            raise ValueError(f"runs 里引用了不存在的 source: {r['source']}")
        if r["receiver"] not in receivers:
            raise ValueError(f"runs 里引用了不存在的 receiver: {r['receiver']}")

    sim = dict(raw.get("simulation", {}) or {})
    sim.setdefault("rays", 4.0e6)
    sim.setdefault("chunk", 1.0e6)
    sim.setdefault("seed", 2024)
    sim.setdefault("direct_light", True)
    sim.setdefault("inflate", 1.03)
    sim.setdefault("direct_samples", 300)
    # YAML 会把 1.0e6 这类写法读成字符串，这里统一转成数值
    sim["rays"] = int(float(sim["rays"]))
    sim["chunk"] = int(float(sim["chunk"]))
    sim["seed"] = int(float(sim["seed"]))
    sim["inflate"] = float(sim["inflate"])
    sim["direct_samples"] = int(float(sim["direct_samples"]))
    sim["direct_light"] = bool(sim["direct_light"])

    scene = Scene(
        name=str(raw.get("name", path.stem)),
        root=root,
        raw=raw,
        spectrum=Spectrum.parse(str(raw.get("spectrum", "mono:550"))),
        system=system,
        baffles=baffles,
        sources=sources,
        receivers=receivers,
        runs=runs,
        simulation=sim,
        focus_info=focus_info,
        path=path,
        overrides=overrides or None,
    )
    return scene


def _merge(base: dict, extra: dict) -> dict:
    for k, v in extra.items():
        if isinstance(v, dict) and isinstance(base.get(k), dict):
            base[k] = _merge(base[k], v)
        else:
            base[k] = v
    return base


def scene_to_dict(scene: Scene) -> dict:
    """把解析后的场景还原成可复现的字典（写进 results/ 便于追溯）。"""
    out = copy.deepcopy(scene.raw)
    out["name"] = scene.name
    out["_resolved"] = {
        "image_distance_mm": float(scene.system.image_distance),
        "image_plane_z_mm": float(scene.system.z[-1]),
        "front_clear_radius_mm": float(scene.system.surfaces[0].semi_aperture),
        "focus": scene.focus_info,
        "baffles": [b.to_dict() for b in scene.baffles],
        "runs": scene.runs,
        "sources_resolved": {
            k: {kk: (list(vv) if isinstance(vv, tuple) else vv) for kk, vv in v.items()}
            for k, v in scene.sources.items()
        },
    }
    return out


__all__ = ["Scene", "load_scene", "scene_to_dict", "Baffle"]