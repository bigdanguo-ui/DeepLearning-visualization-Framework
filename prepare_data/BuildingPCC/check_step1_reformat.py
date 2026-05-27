from __future__ import annotations

import argparse
import json
import random
from dataclasses import dataclass
from pathlib import Path
from typing import Iterable

import numpy as np
import trimesh


DEFAULT_ROOT = Path(r"/mnt/d/dataset/BuildingPCC/0329_tar/step1_reformat")


@dataclass(frozen=True, slots=True)
class NormConfig:
    center: np.ndarray
    scale: float

    @classmethod
    def load(cls, path: Path) -> "NormConfig":
        data = json.loads(path.read_text(encoding="utf-8"))
        center = np.asarray(data["center"], dtype=np.float32).reshape(3)
        scale = float(data["scale"])
        if (not np.isfinite(scale)) or scale <= 0:
            raise ValueError(f"invalid scale in {path}: {scale}")
        return cls(center=center, scale=scale)

    def normalize(self, points: np.ndarray) -> np.ndarray:
        points = np.asarray(points, dtype=np.float32)
        return (points - self.center) / self.scale

    def denormalize(self, points: np.ndarray) -> np.ndarray:
        points = np.asarray(points, dtype=np.float32)
        return points * self.scale + self.center


@dataclass(frozen=True, slots=True)
class SamplePaths:
    root: Path
    split: str
    name: str

    @property
    def sample_root(self) -> Path:
        return self.root / self.split / self.name

    @property
    def world_partial(self) -> Path:
        return self.sample_root / "world_input_partialPC.ply"

    @property
    def world_complete(self) -> Path:
        return self.sample_root / "world_gt_completePC.ply"

    @property
    def world_mesh(self) -> Path:
        return self.sample_root / "world_gt_mesh.obj"

    @property
    def norm_partial(self) -> Path:
        return self.sample_root / "norm_input_partialPC.ply"

    @property
    def norm_complete(self) -> Path:
        return self.sample_root / "norm_gt_completePC.ply"

    @property
    def norm_mesh(self) -> Path:
        return self.sample_root / "norm_gt_mesh.obj"

    @property
    def norm_cfg(self) -> Path:
        return self.sample_root / "norm_cfg.json"

    def missing_files(self) -> list[Path]:
        files = [
            self.world_partial,
            self.world_complete,
            self.world_mesh,
            self.norm_partial,
            self.norm_complete,
            self.norm_mesh,
            self.norm_cfg,
        ]
        return [p for p in files if not p.is_file()]

    @property
    def tag(self) -> str:
        return f"{self.split}/{self.name}"


@dataclass(slots=True)
class MeshData:
    vertices: np.ndarray
    faces: np.ndarray


@dataclass(slots=True)
class SampleData:
    world_partial: np.ndarray
    world_complete: np.ndarray
    world_mesh: MeshData
    norm_partial: np.ndarray
    norm_complete: np.ndarray
    norm_mesh: MeshData
    cfg: NormConfig


@dataclass(frozen=True, slots=True)
class ErrorStats:
    linf: float
    mean: float
    rmse: float

    @classmethod
    def from_arrays(cls, lhs: np.ndarray, rhs: np.ndarray) -> "ErrorStats":
        if lhs.shape != rhs.shape:
            raise ValueError(f"shape mismatch: {lhs.shape} vs {rhs.shape}")
        delta = np.asarray(lhs, dtype=np.float64) - np.asarray(rhs, dtype=np.float64)
        abs_delta = np.abs(delta)
        return cls(
            linf=float(abs_delta.max() if abs_delta.size else 0.0),
            mean=float(abs_delta.mean() if abs_delta.size else 0.0),
            rmse=float(np.sqrt(np.mean(delta * delta)) if delta.size else 0.0),
        )


@dataclass(slots=True)
class SampleReport:
    sample: SamplePaths
    cfg_center_linf: float
    cfg_scale_abs: float
    mesh_center_linf: float
    mesh_max_radius: float
    mesh_outside_sphere: int
    partial_outside_cube: int
    complete_outside_cube: int
    partial_clamped_points: int
    complete_clamped_points: int
    partial_expected_norm_error: ErrorStats
    complete_expected_norm_error: ErrorStats
    mesh_expected_norm_error: ErrorStats
    partial_denorm_error: ErrorStats
    complete_denorm_error: ErrorStats
    mesh_denorm_error: ErrorStats
    cfg_ok: bool
    mesh_unit_sphere_ok: bool
    norm_formula_ok: bool
    denorm_behavior_ok: bool
    overall_ok: bool


class GeometryIO:
    @staticmethod
    def _load(path: Path):
        obj = trimesh.load(path, process=False, maintain_order=True)
        if isinstance(obj, trimesh.Scene):
            values = list(obj.geometry.values())
            if not values:
                raise ValueError(f"empty scene: {path}")
            obj = trimesh.util.concatenate(tuple(values))
        return obj

    @staticmethod
    def read_points(path: Path) -> np.ndarray:
        obj = GeometryIO._load(path)
        vertices = np.asarray(obj.vertices, dtype=np.float32)
        if vertices.ndim != 2 or vertices.shape[1] != 3 or len(vertices) == 0:
            raise ValueError(f"invalid point cloud: {path}")
        return vertices

    @staticmethod
    def read_mesh(path: Path) -> MeshData:
        obj = GeometryIO._load(path)
        if not isinstance(obj, trimesh.Trimesh):
            raise TypeError(f"expected mesh, got {type(obj).__name__}: {path}")
        vertices = np.asarray(obj.vertices, dtype=np.float32)
        faces = np.asarray(obj.faces, dtype=np.int64)
        if vertices.ndim != 2 or vertices.shape[1] != 3 or len(vertices) == 0:
            raise ValueError(f"invalid mesh vertices: {path}")
        if faces.ndim != 2 or faces.shape[1] != 3 or len(faces) == 0:
            raise ValueError(f"invalid mesh faces: {path}")
        return MeshData(vertices=vertices, faces=faces)

    @staticmethod
    def load_sample(paths: SamplePaths) -> SampleData:
        return SampleData(
            world_partial=GeometryIO.read_points(paths.world_partial),
            world_complete=GeometryIO.read_points(paths.world_complete),
            world_mesh=GeometryIO.read_mesh(paths.world_mesh),
            norm_partial=GeometryIO.read_points(paths.norm_partial),
            norm_complete=GeometryIO.read_points(paths.norm_complete),
            norm_mesh=GeometryIO.read_mesh(paths.norm_mesh),
            cfg=NormConfig.load(paths.norm_cfg),
        )


class SampleChecker:
    def __init__(self, tol: float = 5e-5) -> None:
        self.tol = float(tol)

    def check(self, paths: SamplePaths) -> tuple[SampleData, SampleReport]:
        missing = paths.missing_files()
        if missing:
            joined = ", ".join(str(p) for p in missing)
            raise FileNotFoundError(f"{paths.tag} missing files: {joined}")

        data = GeometryIO.load_sample(paths)
        cfg = data.cfg
        tol = self.tol

        world_mesh_expected_center = data.world_mesh.vertices.mean(axis=0)
        world_mesh_expected_scale = np.linalg.norm(
            data.world_mesh.vertices - world_mesh_expected_center,
            axis=1,
        ).max()

        cfg_center_linf = float(np.max(np.abs(world_mesh_expected_center - cfg.center)))
        cfg_scale_abs = float(abs(world_mesh_expected_scale - cfg.scale))
        cfg_ok = cfg_center_linf <= tol and cfg_scale_abs <= tol

        expected_norm_mesh = cfg.normalize(data.world_mesh.vertices)
        expected_norm_partial_raw = cfg.normalize(data.world_partial)
        expected_norm_complete_raw = cfg.normalize(data.world_complete)
        expected_norm_partial = np.clip(expected_norm_partial_raw, -1.0, 1.0)
        expected_norm_complete = np.clip(expected_norm_complete_raw, -1.0, 1.0)

        mesh_expected_norm_error = ErrorStats.from_arrays(data.norm_mesh.vertices, expected_norm_mesh)
        partial_expected_norm_error = ErrorStats.from_arrays(data.norm_partial, expected_norm_partial)
        complete_expected_norm_error = ErrorStats.from_arrays(data.norm_complete, expected_norm_complete)
        norm_formula_ok = all(
            stat.linf <= tol
            for stat in (
                mesh_expected_norm_error,
                partial_expected_norm_error,
                complete_expected_norm_error,
            )
        )

        mesh_center_linf = float(np.abs(data.norm_mesh.vertices.mean(axis=0)).max())
        mesh_radii = np.linalg.norm(data.norm_mesh.vertices, axis=1)
        mesh_max_radius = float(mesh_radii.max())
        mesh_outside_sphere = int(np.count_nonzero(mesh_radii > 1.0 + tol))
        mesh_unit_sphere_ok = (
            mesh_center_linf <= tol and mesh_max_radius <= 1.0 + tol and mesh_outside_sphere == 0
        )

        partial_outside_cube = int(np.count_nonzero(np.any(np.abs(data.norm_partial) > 1.0 + tol, axis=1)))
        complete_outside_cube = int(np.count_nonzero(np.any(np.abs(data.norm_complete) > 1.0 + tol, axis=1)))
        partial_clamped_points = int(np.count_nonzero(np.any(np.abs(expected_norm_partial_raw) > 1.0 + tol, axis=1)))
        complete_clamped_points = int(np.count_nonzero(np.any(np.abs(expected_norm_complete_raw) > 1.0 + tol, axis=1)))

        partial_denorm = cfg.denormalize(data.norm_partial)
        complete_denorm = cfg.denormalize(data.norm_complete)
        mesh_denorm_vertices = cfg.denormalize(data.norm_mesh.vertices)

        partial_denorm_error = ErrorStats.from_arrays(partial_denorm, data.world_partial)
        complete_denorm_error = ErrorStats.from_arrays(complete_denorm, data.world_complete)
        mesh_denorm_error = ErrorStats.from_arrays(mesh_denorm_vertices, data.world_mesh.vertices)

        partial_denorm_ok = (
            partial_denorm_error.linf <= tol
            if partial_clamped_points == 0
            else partial_expected_norm_error.linf <= tol and partial_outside_cube == 0
        )
        complete_denorm_ok = (
            complete_denorm_error.linf <= tol
            if complete_clamped_points == 0
            else complete_expected_norm_error.linf <= tol and complete_outside_cube == 0
        )
        mesh_denorm_ok = mesh_denorm_error.linf <= tol
        denorm_behavior_ok = partial_denorm_ok and complete_denorm_ok and mesh_denorm_ok

        overall_ok = cfg_ok and mesh_unit_sphere_ok and norm_formula_ok and denorm_behavior_ok

        report = SampleReport(
            sample=paths,
            cfg_center_linf=cfg_center_linf,
            cfg_scale_abs=cfg_scale_abs,
            mesh_center_linf=mesh_center_linf,
            mesh_max_radius=mesh_max_radius,
            mesh_outside_sphere=mesh_outside_sphere,
            partial_outside_cube=partial_outside_cube,
            complete_outside_cube=complete_outside_cube,
            partial_clamped_points=partial_clamped_points,
            complete_clamped_points=complete_clamped_points,
            partial_expected_norm_error=partial_expected_norm_error,
            complete_expected_norm_error=complete_expected_norm_error,
            mesh_expected_norm_error=mesh_expected_norm_error,
            partial_denorm_error=partial_denorm_error,
            complete_denorm_error=complete_denorm_error,
            mesh_denorm_error=mesh_denorm_error,
            cfg_ok=cfg_ok,
            mesh_unit_sphere_ok=mesh_unit_sphere_ok,
            norm_formula_ok=norm_formula_ok,
            denorm_behavior_ok=denorm_behavior_ok,
            overall_ok=overall_ok,
        )
        return data, report


class ConsoleReporter:
    @staticmethod
    def _fmt(stats: ErrorStats) -> str:
        return f"linf={stats.linf:.3e}, mean={stats.mean:.3e}, rmse={stats.rmse:.3e}"

    @staticmethod
    def print_sample(report: SampleReport) -> None:
        print("=" * 96)
        print(f"[sample] {report.sample.tag}")
        print(
            f"  cfg                 : center_linf={report.cfg_center_linf:.3e}, "
            f"scale_abs={report.cfg_scale_abs:.3e} | {'PASS' if report.cfg_ok else 'FAIL'}"
        )
        print(
            f"  norm_mesh sphere    : center_linf={report.mesh_center_linf:.3e}, "
            f"max_radius={report.mesh_max_radius:.6f}, outside={report.mesh_outside_sphere} "
            f"| {'PASS' if report.mesh_unit_sphere_ok else 'FAIL'}"
        )
        print(
            f"  norm_formula(mesh)  : {ConsoleReporter._fmt(report.mesh_expected_norm_error)}"
        )
        print(
            f"  norm_formula(partial): {ConsoleReporter._fmt(report.partial_expected_norm_error)}, "
            f"outside_cube={report.partial_outside_cube}, clamped_pts={report.partial_clamped_points}"
        )
        print(
            f"  norm_formula(complete): {ConsoleReporter._fmt(report.complete_expected_norm_error)}, "
            f"outside_cube={report.complete_outside_cube}, clamped_pts={report.complete_clamped_points}"
        )
        print(
            f"  denorm(mesh)        : {ConsoleReporter._fmt(report.mesh_denorm_error)}"
        )
        print(
            f"  denorm(partial)     : {ConsoleReporter._fmt(report.partial_denorm_error)}"
        )
        print(
            f"  denorm(complete)    : {ConsoleReporter._fmt(report.complete_denorm_error)}"
        )
        print(
            f"  conclusion          : norm_formula={'PASS' if report.norm_formula_ok else 'FAIL'}, "
            f"denorm_behavior={'PASS' if report.denorm_behavior_ok else 'FAIL'}, "
            f"overall={'PASS' if report.overall_ok else 'FAIL'}"
        )
        if report.partial_clamped_points > 0 or report.complete_clamped_points > 0:
            print(
                "  note                : partial/complete 反归一化若与 world 不能完全重合，"
                "只要对应点在原始 norm 空间被 clip 到 [-1,1]，这属于预期现象。"
            )

    @staticmethod
    def print_summary(reports: list[SampleReport]) -> None:
        total = len(reports)
        if total == 0:
            print("[summary] no valid samples checked.")
            return

        cfg_pass = sum(r.cfg_ok for r in reports)
        sphere_pass = sum(r.mesh_unit_sphere_ok for r in reports)
        norm_pass = sum(r.norm_formula_ok for r in reports)
        denorm_pass = sum(r.denorm_behavior_ok for r in reports)
        overall_pass = sum(r.overall_ok for r in reports)
        partial_clamped = sum(r.partial_clamped_points for r in reports)
        complete_clamped = sum(r.complete_clamped_points for r in reports)
        worst_mesh_denorm = max(r.mesh_denorm_error.linf for r in reports)
        worst_partial_denorm = max(r.partial_denorm_error.linf for r in reports)
        worst_complete_denorm = max(r.complete_denorm_error.linf for r in reports)

        print("=" * 96)
        print(f"[summary] checked_samples={total}")
        print(f"  cfg_ok              : {cfg_pass}/{total}")
        print(f"  mesh_unit_sphere_ok : {sphere_pass}/{total}")
        print(f"  norm_formula_ok     : {norm_pass}/{total}")
        print(f"  denorm_behavior_ok  : {denorm_pass}/{total}")
        print(f"  overall_ok          : {overall_pass}/{total}")
        print(f"  total_partial_clamp : {partial_clamped}")
        print(f"  total_complete_clamp: {complete_clamped}")
        print(f"  worst_mesh_denorm_linf    : {worst_mesh_denorm:.3e}")
        print(f"  worst_partial_denorm_linf : {worst_partial_denorm:.3e}")
        print(f"  worst_complete_denorm_linf: {worst_complete_denorm:.3e}")

        if overall_pass == total:
            print(
                "  final conclusion    : step1_reformat 逻辑一致。mesh 的归一化/反归一化应可精确回到 world；"
                "partial/complete 若出现反归一化误差，通常由 clip([-1,1]) 引起，且只要 norm 文件与公式结果一致，就不是 bug。"
            )
        else:
            print(
                "  final conclusion    : 存在至少一个样本未通过，请优先排查 cfg、mesh 单位球约束、"
                "以及 norm 文件是否严格等于 normalize(world, cfg) 或 clip(normalize(world, cfg), -1, 1)。"
            )


class PyVistaViewer:
    def __init__(
        self,
        point_size: float = 5.0,
        mesh_opacity: float = 0.22,
        off_screen: bool = False,
    ) -> None:
        try:
            import pyvista as pv
        except ImportError as exc:  # pragma: no cover
            raise ImportError(
                "pyvista is required for visualization. Please `pip install pyvista pyqt5`."
            ) from exc

        self.pv = pv
        self.point_size = float(point_size)
        self.mesh_opacity = float(mesh_opacity)
        self.off_screen = bool(off_screen)

    def show(
        self,
        paths: SamplePaths,
        data: SampleData,
        report: SampleReport,
        screenshot_dir: Path | None = None,
    ) -> None:
        pv = self.pv
        plotter = pv.Plotter(shape=(2, 2), border=False, window_size=(1800, 1200), off_screen=self.off_screen)

        plotter.subplot(0, 0)
        self._add_norm_overview(plotter, data, report)
        plotter.add_text(f"norm space | {paths.tag}", font_size=11)

        plotter.subplot(0, 1)
        self._add_points_overlay(
            plotter,
            world=data.world_partial,
            recon=data.cfg.denormalize(data.norm_partial),
            title=(
                f"partial: world vs denorm(norm)\n"
                f"linf={report.partial_denorm_error.linf:.3e}, clamped={report.partial_clamped_points}"
            ),
        )

        plotter.subplot(1, 0)
        self._add_points_overlay(
            plotter,
            world=data.world_complete,
            recon=data.cfg.denormalize(data.norm_complete),
            title=(
                f"complete: world vs denorm(norm)\n"
                f"linf={report.complete_denorm_error.linf:.3e}, clamped={report.complete_clamped_points}"
            ),
        )

        plotter.subplot(1, 1)
        self._add_mesh_overlay(
            plotter,
            world=data.world_mesh,
            recon=MeshData(vertices=data.cfg.denormalize(data.norm_mesh.vertices), faces=data.norm_mesh.faces),
            title=f"mesh: world vs denorm(norm)\nlinf={report.mesh_denorm_error.linf:.3e}",
        )

        screenshot_path = None
        if screenshot_dir is not None:
            screenshot_dir.mkdir(parents=True, exist_ok=True)
            screenshot_path = screenshot_dir / f"{paths.split}__{paths.name}.png"

        if screenshot_path is not None:
            plotter.show(screenshot=str(screenshot_path))
            print(f"[screenshot] saved to {screenshot_path}")
        else:
            plotter.show()
        plotter.close()

    def _add_norm_overview(self, plotter, data: SampleData, report: SampleReport) -> None:
        pv = self.pv
        sphere = pv.Sphere(radius=1.0, theta_resolution=48, phi_resolution=48)
        geo_sphere = pv.Sphere(radius=1.0, theta_resolution=18, phi_resolution=18)

        plotter.add_mesh(sphere, color="white", opacity=0.08, smooth_shading=True)
        plotter.add_mesh(geo_sphere, color="gray", style="wireframe", opacity=0.35, line_width=1.0)
        plotter.add_mesh(
            pv.PolyData(data.norm_partial),
            color="#ff595e",
            point_size=self.point_size,
            render_points_as_spheres=True,
            label="norm partial",
        )
        plotter.add_mesh(
            pv.PolyData(data.norm_complete),
            color="#1982c4",
            point_size=self.point_size,
            render_points_as_spheres=True,
            label="norm complete",
        )
        plotter.add_mesh(
            self._to_pv_mesh(data.norm_mesh),
            color="#8ac926",
            style="wireframe",
            opacity=0.85,
            line_width=1.2,
            label="norm mesh",
        )
        plotter.add_text(
            f"mesh max_radius={report.mesh_max_radius:.6f}\noutside={report.mesh_outside_sphere}",
            position="lower_left",
            font_size=10,
        )
        plotter.add_legend(face="rectangle", size=(0.22, 0.18))
        self._style(plotter)

    def _add_points_overlay(self, plotter, world: np.ndarray, recon: np.ndarray, title: str) -> None:
        pv = self.pv
        plotter.add_mesh(
            pv.PolyData(world),
            color="#c0c0c0",
            point_size=self.point_size,
            render_points_as_spheres=True,
            opacity=0.55,
            label="world",
        )
        plotter.add_mesh(
            pv.PolyData(recon),
            color="#ff595e",
            point_size=self.point_size * 0.65,
            render_points_as_spheres=True,
            opacity=0.95,
            label="denorm(norm)",
        )
        plotter.add_text(title, font_size=11)
        plotter.add_legend(face="rectangle", size=(0.22, 0.14))
        self._style(plotter)

    def _add_mesh_overlay(self, plotter, world: MeshData, recon: MeshData, title: str) -> None:
        plotter.add_mesh(
            self._to_pv_mesh(world),
            color="#c0c0c0",
            opacity=0.35,
            show_edges=False,
            label="world mesh",
        )
        plotter.add_mesh(
            self._to_pv_mesh(recon),
            color="#1982c4",
            style="wireframe",
            line_width=1.5,
            opacity=0.95,
            label="denorm(norm mesh)",
        )
        plotter.add_text(title, font_size=11)
        plotter.add_legend(face="rectangle", size=(0.25, 0.14))
        self._style(plotter)

    def _to_pv_mesh(self, mesh: MeshData):
        pv = self.pv
        faces = np.hstack([np.full((len(mesh.faces), 1), 3, dtype=np.int64), mesh.faces]).ravel()
        return pv.PolyData(mesh.vertices, faces)

    @staticmethod
    def _style(plotter) -> None:
        plotter.show_axes()
        plotter.show_grid()
        plotter.camera_position = "iso"


class DatasetChecker:
    def __init__(
        self,
        root: Path,
        splits: Iterable[str] = ("train", "val", "test"),
        tol: float = 5e-5,
        seed: int = 0,
    ) -> None:
        self.root = Path(root)
        self.splits = tuple(splits)
        self.seed = int(seed)
        self.rng = random.Random(self.seed)
        self.checker = SampleChecker(tol=tol)

    def collect_samples(self) -> list[SamplePaths]:
        samples: list[SamplePaths] = []
        for split in self.splits:
            split_root = self.root / split
            if not split_root.is_dir():
                continue
            for sample_root in sorted(p for p in split_root.iterdir() if p.is_dir()):
                samples.append(SamplePaths(root=self.root, split=split, name=sample_root.name))
        return samples

    def pick_samples(self, num_samples: int) -> list[SamplePaths]:
        samples = self.collect_samples()
        if not samples:
            raise FileNotFoundError(f"no samples found under {self.root}")
        k = min(int(num_samples), len(samples))
        return self.rng.sample(samples, k=k)

    def run(
        self,
        num_samples: int,
        visualize: bool = True,
        off_screen: bool = False,
        screenshot_dir: Path | None = None,
    ) -> list[SampleReport]:
        chosen = self.pick_samples(num_samples)
        viewer = PyVistaViewer(off_screen=off_screen) if visualize else None
        reports: list[SampleReport] = []

        print(f"[dataset] root={self.root}")
        print(f"[dataset] sampled={len(chosen)} / seed={self.seed}")
        for idx, sample in enumerate(chosen, start=1):
            print(f"\n[{idx}/{len(chosen)}] checking {sample.tag} ...")
            try:
                data, report = self.checker.check(sample)
            except Exception as exc:
                print(f"[skip] {sample.tag} | {exc}")
                continue
            ConsoleReporter.print_sample(report)
            reports.append(report)
            if viewer is not None:
                viewer.show(sample, data, report, screenshot_dir=screenshot_dir)

        ConsoleReporter.print_summary(reports)
        return reports


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Randomly check step1_reformat outputs.")
    parser.add_argument("--root", type=Path, default=DEFAULT_ROOT, help="step1_reformat root")
    parser.add_argument("--splits", nargs="*", default=("train", "val", "test"), help="splits to sample from")
    parser.add_argument("--num-samples", type=int, default=6, help="number of random samples")
    parser.add_argument("--seed", type=int, default=0, help="random seed")
    parser.add_argument("--tol", type=float, default=5e-5, help="numeric tolerance")
    parser.add_argument("--no-vis", action="store_true", help="disable pyvista visualization")
    parser.add_argument("--off-screen", action="store_true", help="off-screen rendering for pyvista")
    parser.add_argument("--screenshot-dir", type=Path, default=None, help="save screenshots instead of interactive show")
    return parser


def main() -> None:
    args = build_parser().parse_args()
    checker = DatasetChecker(
        root=args.root,
        splits=args.splits,
        tol=args.tol,
        seed=args.seed,
    )
    checker.run(
        num_samples=args.num_samples,
        visualize=not args.no_vis,
        off_screen=args.off_screen,
        screenshot_dir=args.screenshot_dir,
    )


if __name__ == "__main__":
    main()
