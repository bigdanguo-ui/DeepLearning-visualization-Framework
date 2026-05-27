from __future__ import annotations

import copy
import json
import os
from dataclasses import dataclass
from multiprocessing import Pool, freeze_support
from pathlib import Path

import laspy
import numpy as np
import open3d as o3d
from tqdm import tqdm

from utils.normalize import normalize_pc_to_unit_sphere, normalize_pc


def clamp_to_unit_cube(points: np.ndarray) -> np.ndarray:
    return np.clip(np.asarray(points, dtype=np.float32), -1.0, 1.0)


@dataclass(frozen=True, slots=True)
class NormConfig:
    center: list[float]
    scale: float

    @classmethod
    def from_points(cls, points: np.ndarray) -> tuple[np.ndarray, "NormConfig"]:
        norm_points, center, scale = normalize_pc_to_unit_sphere(points)
        center = np.asarray(center, dtype=np.float32).reshape(3)
        scale = float(np.asarray(scale).reshape(-1)[0])

        if (not np.isfinite(scale)) or scale <= 0:
            raise ValueError(f"invalid normalization scale: {scale}")

        norm_points = np.asarray(norm_points, dtype=np.float32)
        return norm_points, cls(center=center.tolist(), scale=scale)

    @property
    def center_np(self) -> np.ndarray:
        return np.asarray(self.center, dtype=np.float32)

    def dump(self, path: Path) -> None:
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(
            json.dumps(
                {
                    "center": self.center,
                    "scale": self.scale,
                },
                indent=2,
                ensure_ascii=False,
            ),
            encoding="utf-8",
        )


class GeometryIO:
    @staticmethod
    def read_point_cloud(path: Path) -> o3d.geometry.PointCloud:
        if path.suffix.lower() == ".las":
            return GeometryIO._read_las(path)

        pcd = o3d.io.read_point_cloud(str(path))
        if pcd.is_empty():
            raise ValueError(f"empty point cloud: {path}")
        return pcd

    @staticmethod
    def _read_las(path: Path) -> o3d.geometry.PointCloud:
        las = laspy.read(path)
        points = np.c_[las.x, las.y, las.z].astype(np.float32)
        pcd = o3d.geometry.PointCloud(o3d.utility.Vector3dVector(points))

        dims = {str(dim).lower() for dim in las.point_format.dimension_names}
        if {"red", "green", "blue"} <= dims:
            colors = np.c_[las.red, las.green, las.blue].astype(np.float32)
            colors /= max(colors.max(), 1.0)
            pcd.colors = o3d.utility.Vector3dVector(colors)

        return pcd

    @staticmethod
    def read_mesh(path: Path) -> o3d.geometry.TriangleMesh:
        mesh = o3d.io.read_triangle_mesh(str(path))
        if mesh.is_empty():
            raise ValueError(f"empty mesh: {path}")
        return mesh

    @staticmethod
    def write_point_cloud(pcd: o3d.geometry.PointCloud, path: Path) -> None:
        path.parent.mkdir(parents=True, exist_ok=True)
        if not o3d.io.write_point_cloud(str(path), pcd):
            raise IOError(f"failed to write point cloud: {path}")

    @staticmethod
    def write_mesh(mesh: o3d.geometry.TriangleMesh, path: Path) -> None:
        path.parent.mkdir(parents=True, exist_ok=True)
        if not o3d.io.write_triangle_mesh(str(path), mesh):
            raise IOError(f"failed to write mesh: {path}")

    @staticmethod
    def points_of(pcd: o3d.geometry.PointCloud) -> np.ndarray:
        return np.asarray(pcd.points, dtype=np.float32)

    @staticmethod
    def point_cloud_with_points(
        pcd: o3d.geometry.PointCloud, points: np.ndarray
    ) -> o3d.geometry.PointCloud:
        out = copy.deepcopy(pcd)
        out.points = o3d.utility.Vector3dVector(np.asarray(points, dtype=np.float32))
        return out

    @staticmethod
    def normalize_point_cloud(
        pcd: o3d.geometry.PointCloud, cfg: NormConfig, clamp: bool = False
    ) -> o3d.geometry.PointCloud:
        points = normalize_pc(GeometryIO.points_of(pcd), cfg.center_np, cfg.scale)
        points = np.asarray(points, dtype=np.float32)
        if clamp:
            points = clamp_to_unit_cube(points)
        return GeometryIO.point_cloud_with_points(pcd, points)

    @staticmethod
    def normalize_mesh(
        mesh: o3d.geometry.TriangleMesh, cfg: NormConfig
    ) -> o3d.geometry.TriangleMesh:
        out = copy.deepcopy(mesh)
        verts = np.asarray(out.vertices, dtype=np.float32)
        verts = normalize_pc(verts, cfg.center_np, cfg.scale)
        out.vertices = o3d.utility.Vector3dVector(np.asarray(verts, dtype=np.float32))
        return out


@dataclass(frozen=True, slots=True)
class SamplePaths:
    name: str
    src_root: Path
    split_root: Path

    @property
    def sample_root(self) -> Path:
        return self.split_root / self.name

    @property
    def src_partial(self) -> Path:
        return self.src_root / "partial" / self.name / "01.las"

    @property
    def src_complete(self) -> Path:
        return self.src_root / "complete" / f"{self.name}.ply"

    @property
    def src_mesh(self) -> Path:
        return self.src_root / "model" / f"{self.name}.ply"

    def tgt(self, tag: str, stem: str, suffix: str) -> Path:
        return self.sample_root / f"{tag}_{stem}{suffix}"


class BuildingPCCReformator:
    def __init__(
        self,
        src_root: str | Path,
        tgt_root: str | Path,
        meta_name: str = "BuildingNL.json",
    ) -> None:
        self.src_root = Path(src_root)
        self.tgt_root = Path(tgt_root)
        self.meta = json.loads((self.src_root / meta_name).read_text(encoding="utf-8"))

    def filenames(self, split: str) -> list[str]:
        return self.meta[0][split]

    def run(
        self,
        splits: tuple[str, ...] = ("train",),
        num_workers: int | None = None,
        chunksize: int = 4,
    ) -> None:
        for split in splits:
            self.process_split(split, num_workers=num_workers, chunksize=chunksize)

    def process_split(
        self,
        split: str,
        num_workers: int | None = None,
        chunksize: int = 4,
    ) -> None:
        names = self.filenames(split)
        split_root = self.tgt_root / split
        split_root.mkdir(parents=True, exist_ok=True)

        jobs = [
            SamplePaths(name=name, src_root=self.src_root, split_root=split_root)
            for name in names
        ]

        if num_workers is None:
            # 保守一点，避免把磁盘打满；Open3D/读写通常不适合开太多
            num_workers = max(1, min((os.cpu_count() or 1) - 1, 8))

        print(f"[{split}] {len(jobs)} samples | workers={num_workers}")

        if num_workers <= 1:
            for paths in tqdm(jobs):
                BuildingPCCReformator.process_one(paths)
            return

        with Pool(processes=num_workers) as pool:
            for _ in tqdm(
                pool.imap_unordered(BuildingPCCReformator.process_one, jobs, chunksize=chunksize),
                total=len(jobs),
            ):
                pass

    @staticmethod
    def process_one(paths: SamplePaths) -> None:
        required_files = [
            paths.src_partial,
            paths.src_complete,
            paths.src_mesh,
        ]
        missing_files = [str(p) for p in required_files if not p.is_file()]
        if missing_files:
            print(f"[skip] {paths.name} | missing: {missing_files}")
            return

        partial_pcd = GeometryIO.read_point_cloud(paths.src_partial)
        complete_pcd = GeometryIO.read_point_cloud(paths.src_complete)
        mesh = GeometryIO.read_mesh(paths.src_mesh)

        # world: 只改格式，不改坐标
        GeometryIO.write_point_cloud(partial_pcd, paths.tgt("world", "input_partialPC", ".ply"))
        GeometryIO.write_point_cloud(complete_pcd, paths.tgt("world", "gt_completePC", ".ply"))
        GeometryIO.write_mesh(mesh, paths.tgt("world", "gt_mesh", ".obj"))

        # norm:
        # 1) 用 gt_mesh 计算归一化参数，使 gt_mesh 落到单位球
        # 2) 用同一组 center/scale 处理 partial / complete
        # 3) partial / complete 额外 clamp 到 [-1, 1]^3
        mesh_vertices = np.asarray(mesh.vertices, dtype=np.float32)
        norm_mesh_vertices, cfg = NormConfig.from_points(mesh_vertices)

        norm_mesh = copy.deepcopy(mesh)
        norm_mesh.vertices = o3d.utility.Vector3dVector(norm_mesh_vertices)

        norm_partial_pcd = GeometryIO.normalize_point_cloud(partial_pcd, cfg, clamp=True)
        norm_complete_pcd = GeometryIO.normalize_point_cloud(complete_pcd, cfg, clamp=True)

        GeometryIO.write_point_cloud(norm_partial_pcd, paths.tgt("norm", "input_partialPC", ".ply"))
        GeometryIO.write_point_cloud(norm_complete_pcd, paths.tgt("norm", "gt_completePC", ".ply"))
        GeometryIO.write_mesh(norm_mesh, paths.tgt("norm", "gt_mesh", ".obj"))
        cfg.dump(paths.tgt("norm", "cfg", ".json"))


if __name__ == "__main__":
    freeze_support()  # Windows 下更稳一点

    runner = BuildingPCCReformator(
        src_root=r"/mnt/d/BuildingPCC_NL_50k",
        tgt_root=r"/mnt/d/dataset/BuildingPCC/0329_tar/step1_reformat",
    )
    runner.run(
        ("train", "val", "test"),
        num_workers=16,   # 先从 4 试起
        chunksize=16,
    )