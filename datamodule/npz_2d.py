from __future__ import annotations

from pathlib import Path
from typing import Any, Optional

try:
    import lightning as L
    if not hasattr(L, "LightningDataModule"):
        raise ImportError("lightning.LightningDataModule is unavailable")
except Exception:
    try:
        import pytorch_lightning as L  # type: ignore
        if not hasattr(L, "LightningDataModule"):
            raise ImportError("pytorch_lightning.LightningDataModule is unavailable")
    except Exception:  # pragma: no cover
        class _FallbackLightningDataModule:
            pass

        class _FallbackLightning:
            LightningDataModule = _FallbackLightningDataModule

        L = _FallbackLightning()  # type: ignore

import numpy as np
import torch
from torch.utils.data import DataLoader, Dataset

from model.components.interface import BatchInterface, TensorSpec
from utils.topology_tokenizer import EdgeTopologyTokenizer, EdgeTopologyTokenizerConfig


class NPZ2DDataset(Dataset):
    """
    数据格式:
      root/
        train/
          sample_000000.npz
          ...
        val/
          ...
        test/
          ...

    每个样本 npz 内字段:
      input:
        shape_point      [Ns, 2]
        gvd_point        [Ng, 2]
        edge_point       [Ne, 2]
        query_points     [Q, 2]
        denorm_center    [2]
        denorm_scale     [1]

      target:
        sdf              [Q]
        udf              [Q]
        occ              [Q]
        edge_topology    [N, 3]
    """

    KEYS = (
        "shape_point",
        "gvd_point",
        "edge_point",
        "query_points",
        "denorm_center",
        "denorm_scale",
        "sdf",
        "udf",
        "occ",
        "edge_topology",
    )

    def __init__(
        self,
        root: str,
        split: str,
        tokenizer: Optional[dict[str, Any]] = None,
    ):
        self.root = Path(root)
        self.split = str(split)

        split_root = self.root / self.split
        if not split_root.is_dir():
            raise FileNotFoundError(f"split directory not found: {split_root}")

        self.files = sorted(split_root.glob("*.npz"))
        if not self.files:
            raise FileNotFoundError(f"no '*.npz' found in {split_root}")

        tok_cfg = dict(tokenizer or {})
        self.tokenizer = EdgeTopologyTokenizer(
            EdgeTopologyTokenizerConfig(
                coord_min=float(tok_cfg.get("coord_min", -1.0)),
                coord_max=float(tok_cfg.get("coord_max", 1.0)),
                coord_step=float(tok_cfg.get("coord_step", 0.01)),
                max_next_index=int(tok_cfg.get("max_next_index", 63)),
                coord_abs_thresh=float(tok_cfg.get("coord_abs_thresh", 1e-6)),
                skip_all_zero_rows=bool(tok_cfg.get("skip_all_zero_rows", True)),
            )
        )

    def __len__(self) -> int:
        return len(self.files)

    def __getitem__(self, index: int) -> dict[str, Any]:
        path = self.files[index]

        with np.load(path, allow_pickle=False) as pack:
            missing = [k for k in self.KEYS if k not in pack]
            if missing:
                raise KeyError(f"{path} missing fields: {missing}")
            data = {k: np.asarray(pack[k], dtype=np.float32) for k in self.KEYS}

        shape_point = self._check_points2(data["shape_point"], "shape_point")
        gvd_point = self._check_points2(data["gvd_point"], "gvd_point")
        edge_point = self._check_points2(data["edge_point"], "edge_point")
        query_points = self._check_points2(data["query_points"], "query_points")

        denorm_center = self._check_vector(data["denorm_center"], "denorm_center", 2)
        denorm_scale = self._check_vector(data["denorm_scale"], "denorm_scale", 1)

        sdf = self._check_values1(data["sdf"], "sdf")
        udf = self._check_values1(data["udf"], "udf")
        occ = self._check_values1(data["occ"], "occ")
        edge_topology = self._check_topology(data["edge_topology"], "edge_topology")

        if len(query_points) != len(sdf) or len(query_points) != len(udf) or len(query_points) != len(occ):
            raise ValueError(
                f"{path}: query_points/sdf/udf/occ length mismatch: "
                f"{len(query_points)}, {len(sdf)}, {len(udf)}, {len(occ)}"
            )

        edge_topology_tokens = self.tokenizer.encode(edge_topology)

        return {
            "shape_point": torch.as_tensor(shape_point, dtype=torch.float32),
            "gvd_point": torch.as_tensor(gvd_point, dtype=torch.float32),
            "edge_point": torch.as_tensor(edge_point, dtype=torch.float32),
            "query_points": torch.as_tensor(query_points, dtype=torch.float32),

            "denorm_center": torch.as_tensor(denorm_center, dtype=torch.float32),
            "denorm_scale": torch.as_tensor(denorm_scale, dtype=torch.float32),

            "sdf": torch.as_tensor(sdf, dtype=torch.float32),
            "udf": torch.as_tensor(udf, dtype=torch.float32),
            "occ": torch.as_tensor(occ, dtype=torch.float32),

            "edge_topology": torch.as_tensor(edge_topology, dtype=torch.float32),
            "edge_topology_tokens": torch.as_tensor(edge_topology_tokens, dtype=torch.long),

            "sample_key": f"{self.split}/{path.stem}",
        }

    @staticmethod
    def _check_points2(points: np.ndarray, name: str) -> np.ndarray:
        points = np.asarray(points, dtype=np.float32)
        if points.ndim != 2 or points.shape[1] != 2:
            raise ValueError(f"{name} must have shape (N,2), got {points.shape}")
        if len(points) == 0:
            raise ValueError(f"{name} is empty")
        return points

    @staticmethod
    def _check_values1(values: np.ndarray, name: str) -> np.ndarray:
        values = np.asarray(values, dtype=np.float32).reshape(-1)
        if len(values) == 0:
            raise ValueError(f"{name} is empty")
        return values

    @staticmethod
    def _check_vector(values: np.ndarray, name: str, dim: int) -> np.ndarray:
        values = np.asarray(values, dtype=np.float32).reshape(-1)
        if values.shape[0] != dim:
            raise ValueError(f"{name} must have shape ({dim},), got {values.shape}")
        return values

    @staticmethod
    def _check_topology(values: np.ndarray, name: str) -> np.ndarray:
        values = np.asarray(values, dtype=np.float32)
        if values.ndim != 2 or values.shape[1] != 3:
            raise ValueError(f"{name} must have shape (N,3), got {values.shape}")
        return values


class NPZ2DDataModule(L.LightningDataModule):
    @classmethod
    def gui_default_params(cls) -> dict[str, Any]:
        return {
            "root": "",
            "loader": {
                "batch_size": 1,
                "num_workers": 0,
                "pin_memory": True,
            },
            "tokenizer": {
                "coord_min": -1.0,
                "coord_max": 1.0,
                "coord_step": 0.01,
                "max_next_index": 63,
                "coord_abs_thresh": 1e-6,
                "skip_all_zero_rows": True,
            },
        }

    def __init__(
        self,
        root: str,
        loader: dict,
        tokenizer: Optional[dict[str, Any]] = None,
    ):
        super().__init__()
        self.root = root
        self.loader_cfg = dict(loader or {})
        self.tokenizer_cfg = dict(tokenizer or {})

        self.train_dataset = None
        self.val_dataset = None
        self.test_dataset = None

        self._tokenizer_for_collate = EdgeTopologyTokenizer(
            EdgeTopologyTokenizerConfig(
                coord_min=float(self.tokenizer_cfg.get("coord_min", -1.0)),
                coord_max=float(self.tokenizer_cfg.get("coord_max", 1.0)),
                coord_step=float(self.tokenizer_cfg.get("coord_step", 0.01)),
                max_next_index=int(self.tokenizer_cfg.get("max_next_index", 63)),
                coord_abs_thresh=float(self.tokenizer_cfg.get("coord_abs_thresh", 1e-6)),
                skip_all_zero_rows=bool(self.tokenizer_cfg.get("skip_all_zero_rows", True)),
            )
        )

    @classmethod
    def batch_interface(cls, config: dict[str, Any] | None = None) -> BatchInterface:
        del config
        return BatchInterface(
            outputs={
                "shape_point": TensorSpec("point_cloud_2d", ("B", "N", 2), "float32"),
                "gvd_point": TensorSpec("point_cloud_2d", ("B", "N", 2), "float32"),
                "edge_point": TensorSpec("point_cloud_2d", ("B", "N", 2), "float32"),
                "query_points": TensorSpec("query_points_2d", ("B", "Q", 2), "float32"),
                "denorm_center": TensorSpec("normalization_center_2d", ("B", 2), "float32"),
                "denorm_scale": TensorSpec("normalization_scale", ("B", 1), "float32"),
                "sdf": TensorSpec("sdf_values", ("B", "Q"), "float32"),
                "udf": TensorSpec("udf_values", ("B", "Q"), "float32"),
                "occ": TensorSpec("occupancy_values", ("B", "Q"), "float32"),
                "edge_topology": TensorSpec("edge_topology", ("B", "E", 3), "float32"),
                "edge_topology_tokens": TensorSpec("token_ids", ("B", "T"), "int64"),
            }
        )

    def setup(self, stage: Optional[str] = None):
        if stage in (None, "fit"):
            self.train_dataset = NPZ2DDataset(root=self.root, split="train", tokenizer=self.tokenizer_cfg)
            self.val_dataset = NPZ2DDataset(root=self.root, split="val", tokenizer=self.tokenizer_cfg)
        elif stage == "validate":
            self.val_dataset = NPZ2DDataset(root=self.root, split="val", tokenizer=self.tokenizer_cfg)
        elif stage == "test":
            self.test_dataset = NPZ2DDataset(root=self.root, split="test", tokenizer=self.tokenizer_cfg)

    def _build_loader(self, dataset: Dataset, shuffle: bool, drop_last: bool) -> DataLoader:
        num_workers = int(self.loader_cfg.get("num_workers", 0))
        pad_id = int(self._tokenizer_for_collate.PAD)

        def collate_fn(batch: list[Any]) -> Any:
            return self._collate(batch, pad_id=pad_id)

        return DataLoader(
            dataset,
            batch_size=int(self.loader_cfg.get("batch_size", 1)),
            shuffle=shuffle,
            num_workers=num_workers,
            pin_memory=bool(self.loader_cfg.get("pin_memory", True)),
            persistent_workers=bool(self.loader_cfg.get("persistent_workers", num_workers > 0)) if num_workers > 0 else False,
            drop_last=drop_last,
            collate_fn=collate_fn,
        )

    @classmethod
    def _collate(cls, batch: list[Any], pad_id: int = 0) -> Any:
        elem = batch[0]

        if isinstance(elem, torch.Tensor):
            if all(item.shape == elem.shape for item in batch):
                return torch.stack(batch, dim=0)

            # 对 token 序列做 padding
            if elem.ndim == 1 and elem.dtype in (torch.int64, torch.long):
                max_len = max(int(item.shape[0]) for item in batch)
                out = torch.full((len(batch), max_len), int(pad_id), dtype=elem.dtype)
                for i, item in enumerate(batch):
                    out[i, : item.shape[0]] = item
                return out

            return batch

        if isinstance(elem, dict):
            return {key: cls._collate([item[key] for item in batch], pad_id=pad_id) for key in elem}

        if isinstance(elem, str):
            return batch

        if isinstance(elem, (float, int)):
            return torch.as_tensor(batch)

        return batch

    def train_dataloader(self) -> DataLoader:
        if self.train_dataset is None:
            raise RuntimeError("train_dataset not initialized")
        return self._build_loader(self.train_dataset, shuffle=True, drop_last=True)

    def val_dataloader(self) -> DataLoader:
        if self.val_dataset is None:
            raise RuntimeError("val_dataset not initialized")
        return self._build_loader(self.val_dataset, shuffle=False, drop_last=False)

    def test_dataloader(self) -> DataLoader:
        if self.test_dataset is None:
            raise RuntimeError("test_dataset not initialized")
        return self._build_loader(self.test_dataset, shuffle=False, drop_last=False)


if __name__ == "__main__":
    dataset = NPZ2DDataset(
        root="/path/to/your/dataset",
        split="train",
        tokenizer={
            "coord_min": -1.0,
            "coord_max": 1.0,
            "coord_step": 0.01,
            "max_next_index": 63,
            "skip_all_zero_rows": True,
        },
    )

    sample = dataset[0]
    print(sample.keys())
    for k, v in sample.items():
        if hasattr(v, "shape"):
            print(k, v.shape, v.dtype)
        else:
            print(k, type(v))
