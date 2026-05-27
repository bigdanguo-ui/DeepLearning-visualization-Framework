from __future__ import annotations

import argparse
import hashlib
import json
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import numpy as np
import open3d as o3d
import pyvista as pv
import trimesh


TAGS = ("uniform", "surface", "nearSurface")
NORM_POINT_FILES = {
    "partial": "norm_input_partialPC.ply",
    "complete": "norm_gt_completePC.ply",
}
PTS_FILES = {tag: f"pts_{tag}.ply" for tag in TAGS}
SDF_FILES = {tag: f"sdf_{tag}.npy" for tag in TAGS}
REQUIRED_FILES = (
    "norm_input_partialPC.ply",
    "norm_gt_completePC.ply",
    "norm_gt_mesh.obj",
    "norm_cfg.json",
    "pts_uniform.ply",
    "pts_surface.ply",
    "pts_nearSurface.ply",
    "sdf_uniform.npy",
    "sdf_surface.npy",
    "sdf_nearSurface.npy",
)
NORM_COLORS = {"partial": "orange", "complete": "deepskyblue"}
PTS_COLORS = {"uniform": "tomato", "surface": "limegreen", "nearSurface": "gold"}


@dataclass(frozen=True, slots=True)
class CheckConfig:
    root: Path = Path(r"/mnt/d/dataset/BuildingPCC/0329_tar/step2_process")
    splits: tuple[str, ...] = ("train", "val", "test")
    num_samples: int = 4
    seed: int = 329
    point_size: float = 4.0
    vis_max_points: int = 50_000
    verify_points: int = 4096
    sdf_clim: tuple[float, float] = (-0.1, 0.1)
    sdf_mean_err_tol: float = 2e-4
    sdf_max_err_tol: float = 2e-3
    surface_mean_tol: float = 5e-3
    surface_q95_tol: float = 2e-2
    loose_bound: float = 1.25
    no_vis: bool = False
    off_screen: bool = False
    screenshot_dir: Path | None = None


@dataclass(frozen=True, slots=True)
class SamplePaths:
    split: str
    name: str
    root: Path

    @property
    def sample_root(self) -> Path:
        return self.root / self.split / self.name

    @property
    def sample_id(self) -> str:
        return f"{self.split}/{self.name}"

    def file(self, filename: str) -> Path:
        return self.sample_root / filename

    def missing_files(self) -> list[str]:
        return [filename for filename in REQUIRED_FILES if not self.file(filename).is_file()]


@dataclass(slots=True)
class MetricItem:
    name: str
    ok: bool
    message: str
    level: str = "info"


@dataclass(slots=True)
class CheckReport:
    sample_id: str
    items: list[MetricItem] = field(default_factory=list)
    notes: list[str] = field(default_factory=list)
    hard_fail: bool = False
    soft_warn: bool = False

    def add(self, name: str, ok: bool, message: str, *, hard: bool = False, warn: bool = False) -> None:
        level = "pass" if ok else ("fail" if hard else "warn")
        self.items.append(MetricItem(name=name, ok=ok, message=message, level=level))
        self.hard_fail |= (hard and not ok)
        self.soft_warn |= (warn and not ok)

    def note(self, message: str) -> None:
        self.notes.append(message)

    @property
    def status(self) -> str:
        if self.hard_fail:
            return "FAIL"
        if self.soft_warn:
            return "WARN"
        return "PASS"

    @property
    def conclusion(self) -> str:
        if self.status == "FAIL":
            return "发现硬错误：缺文件 / 非有限值 / 形状不匹配 / SDF 与网格不一致。"
        if self.status == "WARN":
            return "硬检查通过，但软检查存在可疑项，建议结合三联窗继续复核。"
        return "硬检查与软检查均正常，step2_process 结果整体可信。"

    def print(self) -> None:
        print(f"[result] {self.sample_id} -> {self.status}")
        for item in self.items:
            flag = {"pass": "[OK]  ", "warn": "[WARN]", "fail": "[FAIL]"}[item.level]
            print(f"  {flag} {item.name}: {item.message}")
        for note in self.notes:
            print(f"  [NOTE] {note}")
        print(f"  [CONCLUSION] {self.conclusion}")


class DatasetScanner:
    def __init__(self, config: CheckConfig) -> None:
        self.config = config

    def collect(self) -> list[SamplePaths]:
        samples: list[SamplePaths] = []
        for split in self.config.splits:
            split_root = self.config.root / split
            if not split_root.is_dir():
                print(f"[skip] split not found: {split_root}")
                continue
            for sample_dir in sorted(split_root.iterdir()):
                if sample_dir.is_dir():
                    samples.append(SamplePaths(split=split, name=sample_dir.name, root=self.config.root))
        return samples

    def pick(self) -> list[SamplePaths]:
        samples = self.collect()
        if not samples:
            return []
        n = min(self.config.num_samples, len(samples))
        rng = np.random.default_rng(self.config.seed)
        indices = rng.choice(len(samples), size=n, replace=False)
        return [samples[int(i)] for i in indices]


class Step2Sample:
    def __init__(self, paths: SamplePaths) -> None:
        self.paths = paths
        self._cache: dict[str, Any] = {}

    def cfg(self) -> dict[str, Any]:
        key = "cfg"
        if key not in self._cache:
            with self.paths.file("norm_cfg.json").open("r", encoding="utf-8") as f:
                self._cache[key] = json.load(f)
        return self._cache[key]

    def norm_points(self, kind: str) -> np.ndarray:
        key = f"norm::{kind}"
        if key not in self._cache:
            self._cache[key] = self._read_point_cloud(self.paths.file(NORM_POINT_FILES[kind]))
        return self._cache[key]

    def pts(self, tag: str) -> np.ndarray:
        key = f"pts::{tag}"
        if key not in self._cache:
            self._cache[key] = self._read_point_cloud(self.paths.file(PTS_FILES[tag]))
        return self._cache[key]

    def sdf(self, tag: str) -> np.ndarray:
        key = f"sdf::{tag}"
        if key not in self._cache:
            sdf = np.asarray(np.load(self.paths.file(SDF_FILES[tag])), dtype=np.float32).reshape(-1)
            self._cache[key] = sdf
        return self._cache[key]

    def mesh_tm(self) -> trimesh.Trimesh:
        key = "mesh_tm"
        if key not in self._cache:
            mesh = trimesh.load_mesh(self.paths.file("norm_gt_mesh.obj"), process=False)
            if not isinstance(mesh, trimesh.Trimesh) or mesh.faces.size == 0:
                raise ValueError(f"invalid mesh: {self.paths.file('norm_gt_mesh.obj')}")
            self._cache[key] = mesh
        return self._cache[key]

    def mesh_pv(self) -> pv.PolyData:
        key = "mesh_pv"
        if key not in self._cache:
            self._cache[key] = pv.read(self.paths.file("norm_gt_mesh.obj")).extract_surface().triangulate()
        return self._cache[key]

    @staticmethod
    def _read_point_cloud(path: Path) -> np.ndarray:
        pcd = o3d.io.read_point_cloud(str(path))
        points = np.asarray(pcd.points, dtype=np.float32)
        if points.ndim != 2 or points.shape[1] != 3 or points.size == 0:
            raise ValueError(f"invalid point cloud: {path}")
        return points


class SDFOracle:
    def __init__(self, mesh: trimesh.Trimesh) -> None:
        legacy_mesh = o3d.geometry.TriangleMesh(
            o3d.utility.Vector3dVector(np.asarray(mesh.vertices, dtype=np.float32)),
            o3d.utility.Vector3iVector(np.asarray(mesh.faces, dtype=np.int32)),
        )
        self.scene = o3d.t.geometry.RaycastingScene()
        self.scene.add_triangles(o3d.t.geometry.TriangleMesh.from_legacy(legacy_mesh))

    def sdf(self, points: np.ndarray) -> np.ndarray:
        query = o3d.core.Tensor(np.asarray(points, dtype=np.float32))
        return np.asarray(self.scene.compute_signed_distance(query).numpy(), dtype=np.float32).reshape(-1)


class Step2NumericalChecker:
    def __init__(self, config: CheckConfig) -> None:
        self.config = config

    def check(self, sample: Step2Sample) -> CheckReport:
        report = CheckReport(sample_id=sample.paths.sample_id)
        missing = sample.paths.missing_files()
        report.add(
            "required files",
            ok=not missing,
            message="complete" if not missing else f"missing={missing}",
            hard=True,
        )
        if missing:
            return report

        try:
            cfg = sample.cfg()
            report.add("norm_cfg", ok=isinstance(cfg, dict), message=f"keys={list(cfg)[:6]}", hard=True)

            partial = sample.norm_points("partial")
            complete = sample.norm_points("complete")
            mesh = sample.mesh_tm()
            mesh_vertices = np.asarray(mesh.vertices, dtype=np.float32)

            self._check_array(report, "norm partial", partial)
            self._check_array(report, "norm complete", complete)
            self._check_array(report, "mesh vertices", mesh_vertices)
            report.note(
                f"mesh verts={len(mesh.vertices)}, faces={len(mesh.faces)}, watertight={bool(mesh.is_watertight)}"
            )
            report.note(
                f"max|coord| partial={self._max_abs(partial):.4f}, complete={self._max_abs(complete):.4f}, mesh={self._max_abs(mesh_vertices):.4f}"
            )

            oracle = SDFOracle(mesh)
            means: dict[str, float] = {}
            q95s: dict[str, float] = {}
            for tag in TAGS:
                pts = sample.pts(tag)
                sdf = sample.sdf(tag)
                self._check_array(report, f"pts_{tag}", pts)
                self._check_array(report, f"sdf_{tag}", sdf)
                shape_ok = sdf.shape == (len(pts),)
                report.add(
                    f"shape_{tag}",
                    ok=shape_ok,
                    message=f"pts={pts.shape}, sdf={sdf.shape}",
                    hard=True,
                )
                bound = self._max_abs(pts)
                report.add(
                    f"bound_{tag}",
                    ok=bound <= self.config.loose_bound,
                    message=f"max|coord|={bound:.4f} <= {self.config.loose_bound:.2f}",
                    warn=True,
                )

                check_idx = self._pick_indices(sample.paths.sample_id + tag, len(pts), self.config.verify_points)
                sdf_ref = oracle.sdf(pts[check_idx])
                err = np.abs(sdf_ref - sdf[check_idx])
                mean_err = float(err.mean())
                max_err = float(err.max())
                report.add(
                    f"sdf_consistency_{tag}",
                    ok=(mean_err <= self.config.sdf_mean_err_tol and max_err <= self.config.sdf_max_err_tol),
                    message=f"mean|Δ|={mean_err:.2e}, max|Δ|={max_err:.2e}, n={len(check_idx)}",
                    hard=True,
                )

                abs_sdf = np.abs(sdf)
                means[tag] = float(abs_sdf.mean())
                q95s[tag] = float(np.quantile(abs_sdf, 0.95))
                report.note(
                    f"{tag}: n={len(pts)}, mean|sdf|={means[tag]:.5f}, q95|sdf|={q95s[tag]:.5f}, min/max sdf=({float(sdf.min()):.5f}, {float(sdf.max()):.5f})"
                )

            order_ok = means["surface"] <= means["nearSurface"] <= means["uniform"]
            report.add(
                "distribution order",
                ok=order_ok,
                message=(
                    f"mean|sdf| surface={means['surface']:.5f} <= "
                    f"nearSurface={means['nearSurface']:.5f} <= uniform={means['uniform']:.5f}"
                ),
                warn=True,
            )
            surface_ok = (
                means["surface"] <= self.config.surface_mean_tol
                and q95s["surface"] <= self.config.surface_q95_tol
            )
            report.add(
                "surface closeness",
                ok=surface_ok,
                message=(
                    f"mean|sdf|={means['surface']:.5f} <= {self.config.surface_mean_tol:.5f}, "
                    f"q95|sdf|={q95s['surface']:.5f} <= {self.config.surface_q95_tol:.5f}"
                ),
                warn=True,
            )
        except Exception as exc:
            report.add("exception", ok=False, message=str(exc), hard=True)
        return report

    @staticmethod
    def _check_array(report: CheckReport, name: str, array: np.ndarray) -> None:
        finite = bool(np.isfinite(array).all())
        report.add(name, ok=finite, message=f"shape={tuple(array.shape)}, dtype={array.dtype}", hard=True)

    @staticmethod
    def _max_abs(points: np.ndarray) -> float:
        return float(np.abs(points).max()) if points.size else float("nan")

    def _pick_indices(self, key: str, n: int, k: int) -> np.ndarray:
        if n <= k:
            return np.arange(n)
        rng = np.random.default_rng(self._stable_seed(key))
        return np.asarray(rng.choice(n, size=k, replace=False), dtype=np.int64)

    @staticmethod
    def _stable_seed(text: str) -> int:
        return int.from_bytes(hashlib.blake2b(text.encode("utf-8"), digest_size=8).digest(), "little") % (2**32)


class Step2Visualizer:
    def __init__(self, config: CheckConfig) -> None:
        self.config = config

    def show(self, sample: Step2Sample, report: CheckReport) -> None:
        pv.OFF_SCREEN = self.config.off_screen
        plotter = pv.Plotter(shape=(1, 3), window_size=(2200, 760), off_screen=self.config.off_screen)
        mesh = sample.mesh_pv()

        self._draw_norms(plotter, sample, mesh, report)
        self._draw_pts_by_group(plotter, sample, mesh)
        self._draw_pts_by_sdf(plotter, sample, mesh)

        plotter.link_views()
        for i in range(3):
            plotter.subplot(0, i)
            plotter.add_axes(line_width=1)
            plotter.view_isometric()
            plotter.camera.zoom(1.15)

        screenshot = None
        if self.config.screenshot_dir is not None:
            self.config.screenshot_dir.mkdir(parents=True, exist_ok=True)
            screenshot = self.config.screenshot_dir / f"{sample.paths.split}__{sample.paths.name}.png"

        plotter.show(
            title=f"check_step2_reformat | {sample.paths.sample_id} | {report.status}",
            screenshot=str(screenshot) if screenshot is not None else None,
        )

    def _draw_norms(self, plotter: pv.Plotter, sample: Step2Sample, mesh: pv.PolyData, report: CheckReport) -> None:
        plotter.subplot(0, 0)
        plotter.add_text(f"norms | {sample.paths.sample_id} | {report.status}", font_size=11)
        plotter.add_mesh(pv.Sphere(radius=1.0, theta_resolution=96, phi_resolution=96), color="white", opacity=0.06)
        plotter.add_mesh(
            pv.Sphere(radius=1.0, theta_resolution=18, phi_resolution=18),
            color="gray",
            style="wireframe",
            line_width=1,
            opacity=0.35,
        )
        plotter.add_mesh(mesh, color="white", opacity=0.12)
        plotter.add_mesh(mesh, color="silver", style="wireframe", line_width=1, opacity=0.20)
        for kind, color in NORM_COLORS.items():
            points = self._subsample(sample.paths.sample_id + f"::norm::{kind}", sample.norm_points(kind))
            plotter.add_mesh(
                pv.PolyData(points),
                color=color,
                point_size=self.config.point_size,
                render_points_as_spheres=True,
            )
        plotter.add_legend([["norm_input_partialPC", NORM_COLORS["partial"]], ["norm_gt_completePC", NORM_COLORS["complete"]], ["norm_gt_mesh", "white"]])

    def _draw_pts_by_group(self, plotter: pv.Plotter, sample: Step2Sample, mesh: pv.PolyData) -> None:
        plotter.subplot(0, 1)
        plotter.add_text("pts + gt_mesh | solid colors", font_size=11)
        plotter.add_mesh(mesh, color="white", style="wireframe", line_width=1, opacity=0.22)
        for tag, color in PTS_COLORS.items():
            points = self._subsample(sample.paths.sample_id + f"::pts::{tag}", sample.pts(tag))
            plotter.add_mesh(
                pv.PolyData(points),
                color=color,
                point_size=self.config.point_size,
                render_points_as_spheres=True,
            )
        plotter.add_legend([[f"pts_{tag}", color] for tag, color in PTS_COLORS.items()])

    def _draw_pts_by_sdf(self, plotter: pv.Plotter, sample: Step2Sample, mesh: pv.PolyData) -> None:
        plotter.subplot(0, 2)
        plotter.add_text("pts + gt_mesh | color by sdf (coolwarm, clamp [-0.1, 0.1])", font_size=11)
        plotter.add_mesh(mesh, color="white", style="wireframe", line_width=1, opacity=0.18)

        pts_list: list[np.ndarray] = []
        sdf_list: list[np.ndarray] = []
        for tag in TAGS:
            points = sample.pts(tag)
            sdf = sample.sdf(tag)
            if self.config.vis_max_points > 0 and len(points) > self.config.vis_max_points:
                idx = self._pick_vis_indices(sample.paths.sample_id + f"::sdf::{tag}", len(points))
                points = points[idx]
                sdf = sdf[idx]
            pts_list.append(points)
            sdf_list.append(np.clip(sdf, *self.config.sdf_clim))

        cloud = pv.PolyData(np.concatenate(pts_list, axis=0))
        cloud["sdf"] = np.concatenate(sdf_list, axis=0)
        plotter.add_mesh(
            cloud,
            scalars="sdf",
            cmap="coolwarm",
            clim=self.config.sdf_clim,
            point_size=self.config.point_size,
            render_points_as_spheres=True,
            scalar_bar_args={"title": "sdf", "n_labels": 5},
        )

    def _subsample(self, key: str, points: np.ndarray) -> np.ndarray:
        if self.config.vis_max_points <= 0 or len(points) <= self.config.vis_max_points:
            return points
        idx = self._pick_vis_indices(key, len(points))
        return points[idx]

    def _pick_vis_indices(self, key: str, n: int) -> np.ndarray:
        rng = np.random.default_rng(self._stable_seed(key))
        return np.asarray(rng.choice(n, size=self.config.vis_max_points, replace=False), dtype=np.int64)

    @staticmethod
    def _stable_seed(text: str) -> int:
        return int.from_bytes(hashlib.blake2b(text.encode("utf-8"), digest_size=8).digest(), "little") % (2**32)


class Step2CheckRunner:
    def __init__(self, config: CheckConfig) -> None:
        self.config = config
        self.scanner = DatasetScanner(config)
        self.checker = Step2NumericalChecker(config)
        self.visualizer = Step2Visualizer(config)

    def run(self) -> None:
        samples = self.scanner.pick()
        if not samples:
            raise FileNotFoundError(f"no samples found under: {self.config.root}")

        counts = {"PASS": 0, "WARN": 0, "FAIL": 0}
        for idx, paths in enumerate(samples, start=1):
            print("\n" + "=" * 120)
            print(f"[{idx}/{len(samples)}] {paths.sample_id}")
            print("=" * 120)
            sample = Step2Sample(paths)
            report = self.checker.check(sample)
            report.print()
            counts[report.status] += 1
            if not self.config.no_vis:
                self.visualizer.show(sample, report)

        print("\n" + "-" * 120)
        print(
            f"[summary] total={len(samples)} | PASS={counts['PASS']} | WARN={counts['WARN']} | FAIL={counts['FAIL']}"
        )
        if counts["FAIL"] == 0 and counts["WARN"] == 0:
            print("[summary conclusion] 随机抽检未见明显异常。")
        elif counts["FAIL"] == 0:
            print("[summary conclusion] 硬错误未发现，但存在需人工复核的可疑项。")
        else:
            print("[summary conclusion] 已发现硬错误，建议先修复再批量处理。")


def parse_args() -> CheckConfig:
    parser = argparse.ArgumentParser(description="Random visual + numerical checker for step2_process outputs.")
    parser.add_argument("--root", type=Path, default=Path(r"/mnt/d/dataset/BuildingPCC/0329_tar/step2_process"))
    parser.add_argument("--splits", nargs="+", default=["train", "val", "test"])
    parser.add_argument("--num_samples", type=int, default=4)
    parser.add_argument("--seed", type=int, default=329)
    parser.add_argument("--point_size", type=float, default=4.0)
    parser.add_argument("--vis_max_points", type=int, default=50_000)
    parser.add_argument("--verify_points", type=int, default=4096)
    parser.add_argument("--no_vis", action="store_true")
    parser.add_argument("--off_screen", action="store_true")
    parser.add_argument("--screenshot_dir", type=Path, default=None)
    args = parser.parse_args()

    screenshot_dir = args.screenshot_dir
    if args.off_screen and screenshot_dir is None:
        screenshot_dir = args.root / "_check_vis"

    return CheckConfig(
        root=args.root,
        splits=tuple(args.splits),
        num_samples=args.num_samples,
        seed=args.seed,
        point_size=args.point_size,
        vis_max_points=args.vis_max_points,
        verify_points=args.verify_points,
        no_vis=args.no_vis,
        off_screen=args.off_screen,
        screenshot_dir=screenshot_dir,
    )


if __name__ == "__main__":
    Step2CheckRunner(parse_args()).run()
