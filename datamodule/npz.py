
from __future__ import annotations

from pathlib import Path
from typing import Any, Optional

try:
    import lightning as L
    if not hasattr(L, "LightningDataModule"):
        raise ImportError("lightning.LightningDataModule is unavailable")
except Exception:  # pragma: no cover
    try:
        import pytorch_lightning as L  # type: ignore
        if not hasattr(L, "LightningDataModule"):
            raise ImportError("pytorch_lightning.LightningDataModule is unavailable")
    except Exception:  # pragma: no cover
        class _FallbackLightningDataModule:
            def save_hyperparameters(self) -> None:
                return None

        class _FallbackLightning:
            LightningDataModule = _FallbackLightningDataModule

        L = _FallbackLightning()  # type: ignore
import numpy as np
import torch
from torch.utils.data import DataLoader, Dataset

from model.components.interface import BatchInterface, TensorSpec


class NPZDataset(Dataset):
    REQUIRED_KEYS = (
        "input_partialPC",
        "gt_completePC",
        "gt_meshSamplePC",
        "norm_center",
        "norm_scale",
        "pts_uniform",
        "pts_surface",
        "pts_nearSurface",
        "sdf_uniform",
        "sdf_surface",
        "sdf_nearSurface",
    )

    def __init__(
        self,
        root: str,
        split: str,
        num_partial: Optional[int] = None,
        num_surface: Optional[int] = None,
        num_nearSurface: Optional[int] = None,
        num_uniform: Optional[int] = None,
        num_gtCompletePC: Optional[int] = None,
        num_gtMeshSamplePC: Optional[int] = None,
        shuffle: bool = False,
    ):
        self.root = Path(root)
        self.split = str(split)
        self.shuffle = bool(shuffle)

        self.num_partial = self._check_num(num_partial, "num_partial")
        self.num_surface = self._check_num(num_surface, "num_surface")
        self.num_nearSurface = self._check_num(num_nearSurface, "num_nearSurface")
        self.num_uniform = self._check_num(num_uniform, "num_uniform")
        self.num_gtCompletePC = self._check_num(num_gtCompletePC, "num_gtCompletePC")
        self.num_gtMeshSamplePC = self._check_num(num_gtMeshSamplePC, "num_gtMeshSamplePC")

        split_root = self.root / self.split
        if not split_root.is_dir():
            raise FileNotFoundError(f"split directory not found: {split_root}")

        self.files = sorted(split_root.glob("*.npz"))
        if not self.files:
            raise FileNotFoundError(f"no '*.npz' found in {split_root}")

    def __len__(self) -> int:
        return len(self.files)

    def __getitem__(self, index: int) -> dict[str, Any]:
        path = self.files[index]
        sample = self._load_npz(path)

        pts_surface, sdf_surface = self._sample_pair(
            sample["pts_surface"], sample["sdf_surface"], self.num_surface, "pts_surface"
        )
        pts_near, sdf_near = self._sample_pair(
            sample["pts_nearSurface"], sample["sdf_nearSurface"], self.num_nearSurface, "pts_nearSurface"
        )
        pts_uniform, sdf_uniform = self._sample_pair(
            sample["pts_uniform"], sample["sdf_uniform"], self.num_uniform, "pts_uniform"
        )
        input_partial = self._sample_partial_points(sample["input_partialPC"], self.num_partial, "input_partialPC")

        data = {
            "input_partialPC": self._to_tensor(input_partial),
            "gt_completePC": self._to_tensor(
                self._sample_points(sample["gt_completePC"], self.num_gtCompletePC, "gt_completePC")
            ),
            "gt_meshSamplePC": self._to_tensor(
                self._sample_points(sample["gt_meshSamplePC"], self.num_gtMeshSamplePC, "gt_meshSamplePC")
            ),
            "norm_center": self._to_tensor(sample["norm_center"]),
            "norm_scale": self._to_tensor(sample["norm_scale"]),
            "pts_surface": self._to_tensor(pts_surface),
            "sdf_surface": self._to_tensor(sdf_surface),
            "pts_nearSurface": self._to_tensor(pts_near),
            "sdf_nearSurface": self._to_tensor(sdf_near),
            "occ_nearSurface": self._to_tensor((sdf_near <= 0).astype(np.float32)),
            "pts_uniform": self._to_tensor(pts_uniform),
            "sdf_uniform": self._to_tensor(sdf_uniform),
            "occ_uniform": self._to_tensor((sdf_uniform <= 0).astype(np.float32)),
            "sample_key": f"{self.split}/{path.stem}",
        }
        return data

    def _load_npz(self, path: Path) -> dict[str, np.ndarray]:
        with np.load(path, allow_pickle=False) as pack:
            missing = [key for key in self.REQUIRED_KEYS if key not in pack]
            if missing:
                raise KeyError(f"{path} missing fields: {missing}")
            return {key: np.asarray(pack[key], dtype=np.float32) for key in self.REQUIRED_KEYS}

    def _sample_pair(
        self,
        points: np.ndarray,
        values: np.ndarray,
        num: Optional[int],
        name: str,
    ) -> tuple[np.ndarray, np.ndarray]:
        points = self._check_points(points, name)
        values = np.asarray(values, dtype=np.float32).reshape(-1)
        if len(points) != len(values):
            raise ValueError(f"{name} length mismatch: {len(points)} vs {len(values)}")
        if num is None:
            return points, values
        index = self._sample_index(len(points), num)
        return points[index], values[index]

    def _sample_points(self, points: np.ndarray, num: Optional[int], name: str) -> np.ndarray:
        points = self._check_points(points, name)
        if num is None:
            return points
        return points[self._sample_index(len(points), num)]

    def _sample_partial_points(self, points: np.ndarray, num: Optional[int], name: str) -> np.ndarray:
        points = self._check_points(points, name)
        if num is None:
            return points
        if len(points) >= num:
            return self._fps_points(points, num, random_start=self.shuffle)

        pad = np.zeros((num - len(points), 3), dtype=np.float32)
        return np.concatenate([points, pad], axis=0)

    def _sample_index(self, total: int, num: int) -> np.ndarray:
        if num <= total:
            if self.shuffle:
                return np.random.choice(total, size=num, replace=False)
            return np.linspace(0, total - 1, num, dtype=np.int64)

        if self.shuffle:
            return np.random.choice(total, size=num, replace=True)

        repeat = (num + total - 1) // total
        return np.tile(np.arange(total, dtype=np.int64), repeat)[:num]

    @staticmethod
    def _check_points(points: np.ndarray, name: str) -> np.ndarray:
        points = np.asarray(points, dtype=np.float32)
        if points.ndim != 2 or points.shape[1] != 3:
            raise ValueError(f"{name} points must have shape (N, 3), got {points.shape}")
        if len(points) == 0:
            raise ValueError(f"{name} points are empty")
        return points

    @staticmethod
    def _check_num(value: Optional[int], name: str) -> Optional[int]:
        if value is None:
            return None
        value = int(value)
        if value <= 0:
            raise ValueError(f"{name} must be > 0 or None")
        return value

    @staticmethod
    def _fps_points(points: np.ndarray, num: int, random_start: bool = True) -> np.ndarray:
        total = int(len(points))
        if num > total:
            raise ValueError(f"num ({num}) cannot exceed point count ({total}) for FPS")
        if num == total:
            return points.astype(np.float32, copy=False)

        points = np.asarray(points, dtype=np.float32)
        selected = np.empty(num, dtype=np.int64)
        min_dist = np.full(total, np.inf, dtype=np.float32)
        farthest = int(np.random.randint(0, total)) if random_start else 0

        for i in range(num):
            selected[i] = farthest
            current = points[farthest]
            dist = np.sum((points - current) ** 2, axis=1, dtype=np.float32)
            min_dist = np.minimum(min_dist, dist)
            farthest = int(np.argmax(min_dist))

        return points[selected]

    @staticmethod
    def _to_tensor(array: np.ndarray | np.generic) -> torch.Tensor:
        return torch.as_tensor(array, dtype=torch.float32)


class NPZDataModule(L.LightningDataModule):
    @classmethod
    def gui_default_params(cls) -> dict[str, Any]:
        dataset_params = {
            "num_partial": None,
            "num_surface": None,
            "num_nearSurface": None,
            "num_uniform": None,
            "num_gtCompletePC": None,
            "num_gtMeshSamplePC": None,
        }
        return {
            "root": "",
            "loader": {
                "batch_size": 1,
                "num_workers": 0,
                "pin_memory": True,
            },
            "train_dataset": dict(dataset_params),
            "val_dataset": dict(dataset_params),
        }

    def __init__(
        self,
        root: str,
        loader: dict,
        train_dataset: Optional[dict] = None,
        val_dataset: Optional[dict] = None,
    ):
        super().__init__()
        self.save_hyperparameters()

        self.root = root
        self.loader_cfg = dict(loader or {})
        self.train_cfg = dict(train_dataset or {})
        self.val_cfg = dict(val_dataset or {})

        self.train_dataset = None
        self.val_dataset = None

    @classmethod
    def batch_interface(cls, config: dict[str, Any] | None = None) -> BatchInterface:
        cfg = dict(config or {})
        train_cfg = dict(cfg.get("train_dataset") or {})
        val_cfg = dict(cfg.get("val_dataset") or {})

        def count(name: str, fallback: str) -> str | int:
            value = train_cfg.get(name, val_cfg.get(name))
            return int(value) if value is not None else fallback

        partial = count("num_partial", "P")
        surface = count("num_surface", "S")
        near_surface = count("num_nearSurface", "Q")
        uniform = count("num_uniform", "Q")
        gt_complete = count("num_gtCompletePC", "G")
        gt_mesh = count("num_gtMeshSamplePC", "M")
        return BatchInterface(
            outputs={
                "input_partialPC": TensorSpec("point_cloud", ("B", partial, 3), "float32"),
                "gt_completePC": TensorSpec("point_cloud", ("B", gt_complete, 3), "float32"),
                "gt_meshSamplePC": TensorSpec("point_cloud", ("B", gt_mesh, 3), "float32"),
                "norm_center": TensorSpec("normalization_center", ("B", 3), "float32"),
                "norm_scale": TensorSpec("normalization_scale", ("B",), "float32"),
                "pts_surface": TensorSpec("point_cloud", ("B", surface, 3), "float32"),
                "sdf_surface": TensorSpec("sdf_values", ("B", surface), "float32"),
                "pts_nearSurface": TensorSpec("query_points", ("B", near_surface, 3), "float32"),
                "sdf_nearSurface": TensorSpec("sdf_values", ("B", near_surface), "float32"),
                "occ_nearSurface": TensorSpec("occupancy_values", ("B", near_surface), "float32"),
                "pts_uniform": TensorSpec("query_points", ("B", uniform, 3), "float32"),
                "sdf_uniform": TensorSpec("sdf_values", ("B", uniform), "float32"),
                "occ_uniform": TensorSpec("occupancy_values", ("B", uniform), "float32"),
            }
        )

    def setup(self, stage: Optional[str] = None):
        if stage in (None, "fit"):
            self.train_dataset = NPZDataset(
                root=self.root,
                split="train",
                shuffle=True,
                **self.train_cfg,
            )
            self.val_dataset = NPZDataset(
                root=self.root,
                split="val",
                shuffle=False,
                **self.val_cfg,
            )
        elif stage == "validate":
            self.val_dataset = NPZDataset(
                root=self.root,
                split="val",
                shuffle=False,
                **self.val_cfg,
            )

    def _build_loader(self, dataset: Dataset, shuffle: bool, drop_last: bool) -> DataLoader:
        num_workers = int(self.loader_cfg.get("num_workers", 0))
        return DataLoader(
            dataset,
            batch_size=int(self.loader_cfg.get("batch_size", 1)),
            shuffle=shuffle,
            num_workers=num_workers,
            pin_memory=bool(self.loader_cfg.get("pin_memory", True)),
            persistent_workers=bool(self.loader_cfg.get("persistent_workers", num_workers > 0)) if num_workers > 0 else False,
            drop_last=drop_last,
            collate_fn=self._collate,
        )

    @classmethod
    def _collate(cls, batch: list[Any]) -> Any:
        elem = batch[0]

        if isinstance(elem, torch.Tensor):
            if all(item.shape == elem.shape for item in batch):
                return torch.stack(batch, dim=0)
            return batch

        if isinstance(elem, dict):
            return {key: cls._collate([item[key] for item in batch]) for key in elem}

        if isinstance(elem, str):
            return batch

        if isinstance(elem, (float, int)):
            return torch.as_tensor(batch)

        return batch

    def train_dataloader(self) -> DataLoader:
        if self.train_dataset is None:
            raise RuntimeError("train_dataset is not initialized, call setup('fit') first")
        return self._build_loader(self.train_dataset, shuffle=True, drop_last=True)

    def val_dataloader(self) -> DataLoader:
        if self.val_dataset is None:
            raise RuntimeError("val_dataset is not initialized, call setup('fit') or setup('validate') first")
        return self._build_loader(self.val_dataset, shuffle=False, drop_last=False)


if __name__ == "__main__":
    dataset = NPZDataset(
        root=r"/mnt/d/dataset/BuildingPCC/0329_tar/step3_compact",
        split="train",
        num_surface=2048,
        num_nearSurface=2048,
        num_uniform=2048,
    )

    sample = dataset[0]
    print(sample.keys())
