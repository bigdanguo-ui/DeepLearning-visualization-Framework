from __future__ import annotations

import hashlib
import os
import shutil
from dataclasses import dataclass
from functools import partial
from multiprocessing import freeze_support, get_context
from pathlib import Path

# 避免每个子进程内部再开满线程，导致看起来像“卡住”
os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
os.environ.setdefault("MKL_NUM_THREADS", "1")
os.environ.setdefault("NUMEXPR_NUM_THREADS", "1")

import numpy as np
import open3d as o3d
import trimesh
from tqdm import tqdm

TGT_FILENAMES = (
    "norm_input_partialPC.ply",
    "norm_gt_completePC.ply",
    "norm_gt_mesh.obj",
    "norm_cfg.json",
    "gt_meshSamplePC.ply",
    "pts_uniform.ply",
    "pts_surface.ply",
    "pts_nearSurface.ply",
    "sdf_uniform.npy",
    "sdf_surface.npy",
    "sdf_nearSurface.npy",
)

GT_MESH_SAMPLE_POINTS = 16_384


@dataclass(frozen=True, slots=True)
class ProcessConfig:
    num_points: int = 100_000
    near_surface_std: float = 0.02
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

    def src(self, filename: str) -> Path:
        return self.src_sample_root / filename

    def tgt(self, filename: str) -> Path:
        return self.tgt_sample_root / filename

    def ready(self) -> bool:
        return all(self.tgt(filename).is_file() for filename in TGT_FILENAMES)


class GeometryIO:
    @staticmethod
    def write_points(points: np.ndarray, path: Path) -> None:
        path.parent.mkdir(parents=True, exist_ok=True)
        pcd = o3d.geometry.PointCloud()
        pcd.points = o3d.utility.Vector3dVector(np.asarray(points, dtype=np.float32))
        if not o3d.io.write_point_cloud(str(path), pcd):
            raise IOError(f"failed to write point cloud: {path}")

    @staticmethod
    def write_npy(array: np.ndarray, path: Path) -> None:
        path.parent.mkdir(parents=True, exist_ok=True)
        np.save(path, np.asarray(array, dtype=np.float32))

    @staticmethod
    def copy_file(src: Path, dst: Path) -> None:
        dst.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(src, dst)


class MeshSampler:
    def __init__(self, mesh_path: Path, seed: int) -> None:
        mesh = trimesh.load_mesh(mesh_path, process=False)
        if not isinstance(mesh, trimesh.Trimesh) or mesh.faces.size == 0:
            raise ValueError(f"invalid mesh: {mesh_path}")
        self.mesh = mesh
        self.rng = np.random.default_rng(seed)
        self.scene = self._build_scene(mesh)

    @staticmethod
    def _build_scene(mesh: trimesh.Trimesh) -> o3d.t.geometry.RaycastingScene:
        legacy_mesh = o3d.geometry.TriangleMesh(
            o3d.utility.Vector3dVector(np.asarray(mesh.vertices, dtype=np.float32)),
            o3d.utility.Vector3iVector(np.asarray(mesh.faces, dtype=np.int32)),
        )
        scene = o3d.t.geometry.RaycastingScene()
        scene.add_triangles(o3d.t.geometry.TriangleMesh.from_legacy(legacy_mesh))
        return scene

    def sample_uniform(self, n: int) -> np.ndarray:
        return self.rng.uniform(-1.0, 1.0, size=(n, 3)).astype(np.float32)

    def sample_surface(self, n: int) -> np.ndarray:
        points, _ = trimesh.sample.sample_surface(self.mesh, n)
        return np.asarray(points, dtype=np.float32)

    def sample_near_surface(self, n: int, std: float) -> np.ndarray:
        points = self.sample_surface(n)
        noise = self.rng.normal(0.0, std, size=points.shape).astype(np.float32)
        return points + noise

    def sdf(self, points: np.ndarray) -> np.ndarray:
        query = o3d.core.Tensor(np.asarray(points, dtype=np.float32))
        return np.asarray(self.scene.compute_signed_distance(query).numpy(), dtype=np.float32)


class Step2Processor:
    def __init__(
        self,
        src_root: str | Path,
        tgt_root: str | Path,
        config: ProcessConfig | None = None,
    ) -> None:
        self.src_root = Path(src_root)
        self.tgt_root = Path(tgt_root)
        self.config = config or ProcessConfig()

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

        # Open3D 在 POSIX + fork 下容易和 OpenMP 死锁，强制用 spawn 更稳
        ctx = get_context("spawn")
        with ctx.Pool(processes=num_workers) as pool:
            for _ in tqdm(
                pool.imap_unordered(worker, jobs, chunksize=max(1, chunksize)),
                total=len(jobs),
                desc=split,
            ):
                pass


def _process_one(config: ProcessConfig, paths: SamplePaths) -> None:
    if paths.ready() and not config.overwrite:
        return

    required = [
        paths.src("norm_input_partialPC.ply"),
        paths.src("norm_gt_completePC.ply"),
        paths.src("norm_gt_mesh.obj"),
        paths.src("norm_cfg.json"),
    ]
    missing = [str(path) for path in required if not path.is_file()]
    if missing:
        print(f"[skip] {paths.split}/{paths.name} | missing: {missing}")
        return

    sampler = MeshSampler(paths.norm_mesh, seed=_seed(paths))
    uniform = sampler.sample_uniform(config.num_points)
    surface = sampler.sample_surface(config.num_points)
    near_surface = sampler.sample_near_surface(config.num_points, config.near_surface_std)
    gt_mesh_sample = sampler.sample_surface(GT_MESH_SAMPLE_POINTS)

    _copy_norm_files(paths)
    GeometryIO.write_points(gt_mesh_sample, paths.tgt("gt_meshSamplePC.ply"))
    _dump(paths, sampler, "uniform", uniform)
    _dump(paths, sampler, "surface", surface)
    _dump(paths, sampler, "nearSurface", near_surface)


def _seed(paths: SamplePaths) -> int:
    key = f"{paths.split}/{paths.name}".encode("utf-8")
    return int.from_bytes(hashlib.blake2b(key, digest_size=8).digest(), "little") % (2**32)


def _copy_norm_files(paths: SamplePaths) -> None:
    for filename in TGT_FILENAMES[:4]:
        GeometryIO.copy_file(paths.src(filename), paths.tgt(filename))


def _dump(paths: SamplePaths, sampler: MeshSampler, tag: str, points: np.ndarray) -> None:
    GeometryIO.write_points(points, paths.tgt(f"pts_{tag}.ply"))
    GeometryIO.write_npy(sampler.sdf(points), paths.tgt(f"sdf_{tag}.npy"))


def main() -> None:
    src_root = Path(r"/mnt/d/dataset/BuildingPCC/0329_tar/step1_reformat")
    tgt_root = Path(r"/mnt/d/dataset/BuildingPCC/0329_tar/step2_process")

    runner = Step2Processor(
        src_root=src_root,
        tgt_root=tgt_root,
        config=ProcessConfig(
            num_points=50_000,
            near_surface_std=0.02,
            overwrite=False,
        ),
    )
    runner.run(
        splits=("train", "val", "test"),
        num_workers=32,   # 自动选择更稳；别直接开太大
        chunksize=16,
    )


if __name__ == "__main__":
    freeze_support()
    main()