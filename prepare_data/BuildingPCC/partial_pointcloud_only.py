
from __future__ import annotations

import hashlib
import os
from dataclasses import dataclass
from functools import partial
from multiprocessing import freeze_support, get_context
from pathlib import Path

os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
os.environ.setdefault("MKL_NUM_THREADS", "1")
os.environ.setdefault("NUMEXPR_NUM_THREADS", "1")

import numpy as np
import open3d as o3d
import trimesh
from tqdm import tqdm


TARGET_FILENAME = "norm_input_partialPC.ply"


@dataclass(frozen=True, slots=True)
class PartialConfig:
    surface_points: int = 50000
    keep_points: int = 256
    min_views: int = 1
    max_views: int = 3
    min_remaining_points_per_view: int = 128
    view_radius: float = 2.5
    overwrite: bool = False


@dataclass(frozen=True, slots=True)
class SamplePaths:
    split: str
    name: str
    src_root: Path
    tgt_root: Path

    @property
    def src_sample_root(self) -> Path:
        return self.src_root / self.split / self.name

    @property
    def tgt_sample_root(self) -> Path:
        return self.tgt_root / self.split / self.name

    @property
    def norm_mesh(self) -> Path:
        return self.src_sample_root / "norm_gt_mesh.obj"

    def tgt(self, filename: str) -> Path:
        return self.tgt_sample_root / filename

    def ready(self) -> bool:
        return self.tgt(TARGET_FILENAME).is_file()


class GeometryIO:
    @staticmethod
    def write_points(points: np.ndarray, path: Path) -> None:
        path.parent.mkdir(parents=True, exist_ok=True)
        pcd = o3d.geometry.PointCloud()
        pcd.points = o3d.utility.Vector3dVector(np.asarray(points, dtype=np.float32))
        ok = o3d.io.write_point_cloud(str(path), pcd)
        if not ok:
            raise IOError(f"failed to write point cloud: {path}")


class PartialPointCloudSampler:
    def __init__(self, mesh_path: Path, seed: int) -> None:
        mesh = trimesh.load_mesh(mesh_path, process=False)
        if not isinstance(mesh, trimesh.Trimesh) or mesh.faces.size == 0:
            raise ValueError(f"invalid mesh: {mesh_path}")
        self.mesh = mesh
        self.rng = np.random.default_rng(seed)

    def sample_surface(self, n: int) -> np.ndarray:
        points, _ = trimesh.sample.sample_surface(self.mesh, n)
        return np.asarray(points, dtype=np.float32)

    def random_viewpoint(self, radius: float) -> np.ndarray:
        direction = self.rng.normal(size=3).astype(np.float32)
        norm = float(np.linalg.norm(direction))
        if norm < 1e-12:
            direction = np.array([1.0, 0.0, 0.0], dtype=np.float32)
            norm = 1.0
        direction /= norm
        return direction * float(radius)

    def remove_visible_points_once(self, points: np.ndarray, viewpoint: np.ndarray) -> np.ndarray:
        points = np.asarray(points, dtype=np.float32)

        # Open3D 的 hidden_point_removal 内部依赖 qhull，少于 4 个点时会直接报错
        if len(points) < 4:
            return points

        pcd = o3d.geometry.PointCloud()
        pcd.points = o3d.utility.Vector3dVector(points)

        pts = np.asarray(pcd.points)
        diameter = np.linalg.norm(pts.max(axis=0) - pts.min(axis=0))
        radius = max(float(diameter) * 100.0, 1.0)

        try:
            _, visible_idx = pcd.hidden_point_removal(viewpoint.astype(np.float64), radius)
        except RuntimeError:
            # 极端退化情况（共线 / 共面过强等）下也可能触发 qhull 失败
            return points

        visible_idx = np.asarray(visible_idx, dtype=np.int64)
        if visible_idx.size == 0:
            return points

        visible_mask = np.zeros(len(points), dtype=bool)
        visible_mask[visible_idx] = True

        remain_points = points[~visible_mask]

        # 避免某一次视角把点删得过于极端，后续流程无法继续
        if len(remain_points) < 4:
            return points

        return np.asarray(remain_points, dtype=np.float32)

    def build_partial_points(
        self,
        surface_points: np.ndarray,
        keep_points: int,
        min_views: int,
        max_views: int,
        min_remaining_points_per_view: int,
        view_radius: float,
    ) -> np.ndarray:
        if min_views < 1 or max_views < min_views:
            raise ValueError(f"invalid view range: min_views={min_views}, max_views={max_views}")

        current = np.asarray(surface_points, dtype=np.float32)
        num_views = int(self.rng.integers(min_views, max_views + 1))

        for _ in range(num_views):
            viewpoint = self.random_viewpoint(view_radius)
            updated = self.remove_visible_points_once(current, viewpoint)
            if len(updated) >= min_remaining_points_per_view:
                current = updated

        if len(current) >= keep_points:
            choice = self.rng.choice(len(current), size=keep_points, replace=False)
            partial = current[choice]
            return np.asarray(partial, dtype=np.float32)

        need = keep_points - len(current)
        extra = self.sample_surface(need)
        partial = np.concatenate([current, extra], axis=0)

        if len(partial) > keep_points:
            choice = self.rng.choice(len(partial), size=keep_points, replace=False)
            partial = partial[choice]

        return np.asarray(partial, dtype=np.float32)


class PartialProcessor:
    def __init__(
        self,
        src_root: str | Path,
        tgt_root: str | Path,
        config: PartialConfig | None = None,
    ) -> None:
        self.src_root = Path(src_root)
        self.tgt_root = Path(tgt_root)
        self.config = config or PartialConfig()

    def run(
        self,
        splits: tuple[str, ...] = ("train", "val", "test"),
        num_workers: int | None = None,
        chunksize: int = 1,
    ) -> None:
        for split in splits:
            self.process_split(split, num_workers=num_workers, chunksize=chunksize)

    def process_split(
        self,
        split: str,
        num_workers: int | None = None,
        chunksize: int = 1,
    ) -> None:
        split_src_root = self.src_root / split
        if not split_src_root.is_dir():
            print(f"[skip] split not found: {split_src_root}")
            return

        jobs = [
            SamplePaths(split=split, name=sample_dir.name, src_root=self.src_root, tgt_root=self.tgt_root)
            for sample_dir in sorted(split_src_root.iterdir())
            if sample_dir.is_dir()
        ]

        if num_workers is None:
            cpu = os.cpu_count() or 1
            num_workers = max(1, min(cpu // 2 if cpu > 2 else cpu, 8))

        print(f"[{split}] {len(jobs)} samples | workers={num_workers}")

        worker = partial(_process_one, self.config)
        if num_workers <= 1:
            for paths in tqdm(jobs, desc=split):
                worker(paths)
            return

        ctx = get_context("spawn")
        with ctx.Pool(processes=num_workers) as pool:
            for _ in tqdm(
                pool.imap_unordered(worker, jobs, chunksize=max(1, chunksize)),
                total=len(jobs),
                desc=split,
            ):
                pass


def _seed(paths: SamplePaths) -> int:
    key = f"{paths.split}/{paths.name}".encode("utf-8")
    return int.from_bytes(hashlib.blake2b(key, digest_size=8).digest(), "little") % (2**32)


def _process_one(config: PartialConfig, paths: SamplePaths) -> None:
    if paths.ready() and not config.overwrite:
        return

    if not paths.norm_mesh.is_file():
        print(f"[skip] {paths.split}/{paths.name} | missing: {paths.norm_mesh}")
        return

    sampler = PartialPointCloudSampler(paths.norm_mesh, seed=_seed(paths))
    surface_points = sampler.sample_surface(config.surface_points)
    partial_points = sampler.build_partial_points(
        surface_points=surface_points,
        keep_points=config.keep_points,
        min_views=config.min_views,
        max_views=config.max_views,
        min_remaining_points_per_view=config.min_remaining_points_per_view,
        view_radius=config.view_radius,
    )
    GeometryIO.write_points(partial_points, paths.tgt(TARGET_FILENAME))


def main() -> None:
    src_root = Path(r"/mnt/d/dataset/BuildingPCC/0329_tar/step1_reformat")
    tgt_root = Path(r"/mnt/d/dataset/BuildingPCC/0329_tar/step2_process")

    runner = PartialProcessor(
        src_root=src_root,
        tgt_root=tgt_root,
        config=PartialConfig(
            surface_points=50000,
            keep_points=256,
            min_views=1,
            max_views=3,
            min_remaining_points_per_view=128,
            view_radius=2.5,
            overwrite=False,
        ),
    )
    runner.run(
        splits=("train", "val", "test"),
        num_workers=8,
        chunksize=8,
    )


if __name__ == "__main__":
    freeze_support()
    main()
