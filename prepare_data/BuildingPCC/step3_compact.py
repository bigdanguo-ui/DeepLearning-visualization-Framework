from __future__ import annotations

import argparse
import json
import os
from dataclasses import dataclass
from functools import partial
from multiprocessing import freeze_support, get_context
from pathlib import Path
from typing import Any, Iterable

# 避免每个子进程内部再开满线程，导致 CPU 过度竞争或看起来“卡住”
os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
os.environ.setdefault("MKL_NUM_THREADS", "1")
os.environ.setdefault("NUMEXPR_NUM_THREADS", "1")

import numpy as np
import trimesh
from tqdm import tqdm


@dataclass(frozen=True, slots=True)
class CompactConfig:
    overwrite: bool = False
    compressed: bool = True


@dataclass(frozen=True, slots=True)
class SamplePaths:
    split: str
    name: str
    src_root: Path

    @property
    def root(self) -> Path:
        return self.src_root / self.split / self.name

    def src(self, filename: str) -> Path:
        return self.root / filename

    def out(self, out_root: Path) -> Path:
        return out_root / self.split / f"{self.name}.npz"

    def required(self) -> tuple[Path, ...]:
        return (
            #self.src("norm_input_partialPC.ply"),
            #self.src("norm_gt_completePC.ply"),
            #self.src("norm_cfg.json"),
            #self.src("gt_meshSamplePC.ply"),
            #self.src("pts_uniform.ply"),
            #self.src("pts_surface.ply"),
            #self.src("pts_nearSurface.ply"),
            #self.src("sdf_uniform.npy"),
            #self.src("sdf_surface.npy"),
            #self.src("sdf_nearSurface.npy"),
            self.src("norm_input_partialPC.ply"),
        )

    def missing(self) -> list[str]:
        return [str(path) for path in self.required() if not path.is_file()]


class PointCloudIO:
    @staticmethod
    def read_ply_points(path: Path) -> np.ndarray:
        obj = trimesh.load(path, process=False)
        points = np.asarray(getattr(obj, "vertices", None), dtype=np.float32)
        if points.ndim != 2 or points.shape[1] != 3 or len(points) == 0:
            raise ValueError(f"invalid point cloud: {path}")
        return points


class NormConfigIO:
    CENTER_KEYS = ("norm_center", "center")
    SCALE_KEYS = ("norm_scale", "scale")

    @classmethod
    def load(cls, path: Path) -> tuple[np.ndarray, np.ndarray]:
        raw = json.loads(path.read_text(encoding="utf-8"))
        center = cls._extract(raw, cls.CENTER_KEYS, path, expected_size=3)
        scale = cls._extract(raw, cls.SCALE_KEYS, path)
        return center, scale

    @classmethod
    def _extract(
        cls,
        obj: Any,
        keys: tuple[str, ...],
        path: Path,
        expected_size: int | None = None,
    ) -> np.ndarray:
        value = cls._find_first(obj, keys)
        if value is None:
            raise KeyError(f"cannot find {keys} in {path}")

        array = np.asarray(value, dtype=np.float32).reshape(-1)
        if array.size == 0:
            raise ValueError(f"empty field {keys} in {path}")
        if expected_size is not None and array.size != expected_size:
            raise ValueError(
                f"invalid field {keys} in {path}: expected {expected_size}, got {array.size}"
            )
        return array if array.size > 1 else array.reshape(())

    @classmethod
    def _find_first(cls, obj: Any, keys: tuple[str, ...]) -> Any | None:
        if isinstance(obj, dict):
            lowered = {str(key).lower(): key for key in obj}
            for key in keys:
                matched = lowered.get(key.lower())
                if matched is not None:
                    return obj[matched]
            for value in obj.values():
                found = cls._find_first(value, keys)
                if found is not None:
                    return found
            return None

        if isinstance(obj, (list, tuple)):
            for item in obj:
                found = cls._find_first(item, keys)
                if found is not None:
                    return found
        return None


class SampleBuilder:
    def build(self, paths: SamplePaths) -> dict[str, np.ndarray]:
        norm_center, norm_scale = NormConfigIO.load(paths.src("norm_cfg.json"))
        return {
            "input_partialPC": PointCloudIO.read_ply_points(paths.src("norm_input_partialPC.ply")),
            "gt_completePC": PointCloudIO.read_ply_points(paths.src("norm_gt_completePC.ply")),
            "gt_meshSamplePC": PointCloudIO.read_ply_points(paths.src("gt_meshSamplePC.ply")),
            "norm_center": norm_center,
            "norm_scale": norm_scale,
            "pts_uniform": PointCloudIO.read_ply_points(paths.src("pts_uniform.ply")),
            "pts_surface": PointCloudIO.read_ply_points(paths.src("pts_surface.ply")),
            "pts_nearSurface": PointCloudIO.read_ply_points(paths.src("pts_nearSurface.ply")),
            "sdf_uniform": np.load(paths.src("sdf_uniform.npy")).astype(np.float32, copy=False),
            "sdf_surface": np.load(paths.src("sdf_surface.npy")).astype(np.float32, copy=False),
            "sdf_nearSurface": np.load(paths.src("sdf_nearSurface.npy")).astype(np.float32, copy=False),
        }


class NPZWriter:
    def __init__(self, compressed: bool = True) -> None:
        self._save = np.savez_compressed if compressed else np.savez

    def write(self, path: Path, sample: dict[str, np.ndarray]) -> None:
        path.parent.mkdir(parents=True, exist_ok=True)
        self._save(path, **sample)


class Step3Compactor:
    def __init__(
        self,
        src_root: str | Path,
        out_root: str | Path,
        config: CompactConfig | None = None,
    ) -> None:
        self.src_root = Path(src_root)
        self.out_root = Path(out_root)
        self.config = config or CompactConfig()

    def run(
        self,
        splits: Iterable[str] = ("train", "val", "test"),
        num_workers: int | None = None,
        chunksize: int = 1,
    ) -> None:
        for split in splits:
            self.compact_split(str(split), num_workers=num_workers, chunksize=chunksize)

    def compact_split(
        self,
        split: str,
        num_workers: int | None = None,
        chunksize: int = 1,
    ) -> None:
        jobs = self._collect_jobs(split)
        if not jobs:
            print(f"[skip] {split}: no valid samples")
            return

        split_out = self.out_root / split
        self._prepare_output(split_out)

        if num_workers is None:
            cpu = os.cpu_count() or 1
            num_workers = max(1, min(cpu // 2 if cpu > 2 else cpu, 8))

        print(f"[{split}] {len(jobs)} samples | workers={num_workers}")

        worker = partial(_compact_one, self.config, self.out_root)
        if num_workers <= 1:
            for paths in tqdm(jobs, desc=f"compact-{split}"):
                worker(paths)
            return

        # 参考 step2_process.py：强制使用 spawn，避免多线程库在 fork 下不稳定
        ctx = get_context("spawn")
        with ctx.Pool(processes=num_workers) as pool:
            for _ in tqdm(
                pool.imap_unordered(worker, jobs, chunksize=max(1, chunksize)),
                total=len(jobs),
                desc=f"compact-{split}",
            ):
                pass

    def _collect_jobs(self, split: str) -> list[SamplePaths]:
        split_root = self.src_root / split
        if not split_root.is_dir():
            print(f"[skip] split not found: {split_root}")
            return []

        jobs: list[SamplePaths] = []
        for sample_dir in sorted(split_root.iterdir()):
            if not sample_dir.is_dir():
                continue
            paths = SamplePaths(split=split, name=sample_dir.name, src_root=self.src_root)
            missing = paths.missing()
            if missing:
                print(f"[skip] {split}/{sample_dir.name} | missing: {missing}")
                continue
            jobs.append(paths)
        return jobs

    def _prepare_output(self, split_out: Path) -> None:
        split_out.mkdir(parents=True, exist_ok=True)
        existing = sorted(split_out.glob("*.npz"))
        if not existing:
            return
        if not self.config.overwrite:
            raise FileExistsError(
                f"existing npz files found in {split_out}; set overwrite=True to replace them"
            )
        for path in existing:
            path.unlink()


def _compact_one(config: CompactConfig, out_root: Path, paths: SamplePaths) -> None:
    sample = SampleBuilder().build(paths)
    NPZWriter(compressed=config.compressed).write(paths.out(out_root), sample)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Compact step2 outputs into per-sample NPZ files.")
    parser.add_argument(
        "--src-root",
        type=Path,
        default=Path(r"/mnt/d/dataset/BuildingPCC/0329_tar/step_partial_only"),
        help="step2_process output root",
    )
    parser.add_argument(
        "--out-root",
        type=Path,
        default=Path(r"/mnt/d/dataset/BuildingPCC/0329_tar/step3_compact"),
        help="per-sample NPZ output root",
    )
    parser.add_argument("--splits", nargs="+", default=["train", "val", "test"])
    parser.add_argument("--overwrite", action="store_true")
    parser.add_argument(
        "--no-compress",
        action="store_true",
        help="use np.savez instead of np.savez_compressed",
    )
    parser.add_argument(
        "--num-workers",
        type=int,
        default=32,
        help="number of worker processes",
    )
    parser.add_argument(
        "--chunksize",
        type=int,
        default=16,
        help="chunksize for pool.imap_unordered",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    Step3Compactor(
        src_root=args.src_root,
        out_root=args.out_root,
        config=CompactConfig(
            overwrite=args.overwrite,
            compressed=not args.no_compress,
        ),
    ).run(
        splits=args.splits,
        num_workers=args.num_workers,
        chunksize=args.chunksize,
    )


if __name__ == "__main__":
    freeze_support()
    main()