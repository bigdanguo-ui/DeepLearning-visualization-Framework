from __future__ import annotations

from dataclasses import dataclass
from typing import List, Sequence

import numpy as np


@dataclass
class EdgeTopologyTokenizerConfig:
    coord_min: float = -1.00
    coord_max: float = 1.00
    coord_step: float = 0.01
    max_next_index: int = 255
    coord_abs_thresh: float = 1e-6
    skip_all_zero_rows: bool = False


class EdgeTopologyTokenizer:
    """
    将 edge_topology: [N, 3] = [x, y, next_index]
    token 化为离散整数序列。

    序列格式:
        [SOS, ROW, X, Y, N, ROW, X, Y, N, ..., EOS]

    其中:
        X/Y 是 0.01 精度量化后的坐标 token
        N 是 next_index token
    """

    def __init__(self, cfg: EdgeTopologyTokenizerConfig | None = None) -> None:
        self.cfg = cfg or EdgeTopologyTokenizerConfig()

        self.coord_min = float(self.cfg.coord_min)
        self.coord_max = float(self.cfg.coord_max)
        self.coord_step = float(self.cfg.coord_step)
        self.max_next_index = int(self.cfg.max_next_index)
        self.coord_abs_thresh = float(self.cfg.coord_abs_thresh)
        self.skip_all_zero_rows = bool(self.cfg.skip_all_zero_rows)

        if self.coord_step <= 0:
            raise ValueError("coord_step must be > 0")
        if self.coord_max <= self.coord_min:
            raise ValueError("coord_max must be > coord_min")
        if self.max_next_index < 0:
            raise ValueError("max_next_index must be >= 0")

        # 坐标量化桶数
        self.num_coord_bins = int(round((self.coord_max - self.coord_min) / self.coord_step)) + 1

        # ===== special tokens =====
        self.PAD = 0
        self.SOS = 1
        self.EOS = 2
        self.ROW = 3

        # ===== coordinate token range =====
        self.coord_token_offset = 4
        self.coord_token_end = self.coord_token_offset + self.num_coord_bins - 1

        # ===== next index token range =====
        self.next_token_offset = self.coord_token_end + 1
        self.next_token_end = self.next_token_offset + self.max_next_index

        self.vocab_size = self.next_token_end + 1

    # -------------------------
    # 基础映射
    # -------------------------
    def _clip_and_quantize_coord(self, value: float) -> int:
        v = float(np.clip(value, self.coord_min, self.coord_max))
        q = int(round((v - self.coord_min) / self.coord_step))
        q = max(0, min(q, self.num_coord_bins - 1))
        return q

    def _dequantize_coord_bin(self, q: int) -> float:
        q = int(q)
        if q < 0 or q >= self.num_coord_bins:
            raise ValueError(f"coord bin out of range: {q}")
        return self.coord_min + q * self.coord_step

    def coord_to_token(self, value: float) -> int:
        q = self._clip_and_quantize_coord(value)
        return self.coord_token_offset + q

    def token_to_coord(self, token: int) -> float:
        token = int(token)
        if token < self.coord_token_offset or token > self.coord_token_end:
            raise ValueError(f"not a coordinate token: {token}")
        q = token - self.coord_token_offset
        return self._dequantize_coord_bin(q)

    def next_index_to_token(self, idx: int) -> int:
        idx = int(idx)
        if idx < 0 or idx > self.max_next_index:
            raise ValueError(f"next index out of range: {idx}, max={self.max_next_index}")
        return self.next_token_offset + idx

    def token_to_next_index(self, token: int) -> int:
        token = int(token)
        if token < self.next_token_offset or token > self.next_token_end:
            raise ValueError(f"not a next-index token: {token}")
        return token - self.next_token_offset

    # -------------------------
    # 编码 / 解码
    # -------------------------
    def _is_zero_row(self, row: np.ndarray) -> bool:
        return bool(np.all(np.abs(row) <= self.coord_abs_thresh))

    def encode_row(self, row: Sequence[float]) -> List[int]:
        row = np.asarray(row, dtype=np.float32).reshape(3)
        x, y, nxt = float(row[0]), float(row[1]), int(round(float(row[2])))

        return [
            self.ROW,
            self.coord_to_token(x),
            self.coord_to_token(y),
            self.next_index_to_token(nxt),
        ]

    def decode_row(self, row_tokens: Sequence[int]) -> np.ndarray:
        if len(row_tokens) != 4:
            raise ValueError(f"row token length must be 4, got {len(row_tokens)}")

        row_tokens = list(map(int, row_tokens))
        if row_tokens[0] != self.ROW:
            raise ValueError("row must start with ROW token")

        x = self.token_to_coord(row_tokens[1])
        y = self.token_to_coord(row_tokens[2])
        nxt = float(self.token_to_next_index(row_tokens[3]))

        return np.asarray([x, y, nxt], dtype=np.float32)

    def encode(self, edge_topology: np.ndarray, add_sos: bool = True, add_eos: bool = True) -> np.ndarray:
        """
        edge_topology: [N, 3]
        返回: [L]
        """
        edge_topology = np.asarray(edge_topology, dtype=np.float32)
        if edge_topology.ndim != 2 or edge_topology.shape[1] != 3:
            raise ValueError(f"edge_topology must have shape [N, 3], got {edge_topology.shape}")

        tokens: List[int] = []

        if add_sos:
            tokens.append(self.SOS)

        for row in edge_topology:
            if self.skip_all_zero_rows and self._is_zero_row(row):
                continue
            tokens.extend(self.encode_row(row))

        if add_eos:
            tokens.append(self.EOS)

        return np.asarray(tokens, dtype=np.int64)

    def decode(self, tokens: Sequence[int], max_rows: int | None = None) -> np.ndarray:
        """
        更鲁棒的 token 序列 -> [N, 3]
        忽略 PAD/SOS，遇到 EOS 停止。
        只有在看到完整的 [ROW, X, Y, N] 且类型合法时才解码一行。
        非法 token 会被跳过，而不是直接报错。
        """
        tokens = list(map(int, tokens))
        rows = []
        i = 0

        while i < len(tokens):
            tok = tokens[i]

            if tok == self.PAD or tok == self.SOS:
                i += 1
                continue

            if tok == self.EOS:
                break

            if tok != self.ROW:
                i += 1
                continue

            # 必须有完整 4 个 token
            if i + 3 >= len(tokens):
                break

            x_tok = tokens[i + 1]
            y_tok = tokens[i + 2]
            n_tok = tokens[i + 3]

            is_coord_x = self.coord_token_offset <= x_tok <= self.coord_token_end
            is_coord_y = self.coord_token_offset <= y_tok <= self.coord_token_end
            is_next_n = self.next_token_offset <= n_tok <= self.next_token_end

            if is_coord_x and is_coord_y and is_next_n:
                row = np.asarray(
                    [
                        self.token_to_coord(x_tok),
                        self.token_to_coord(y_tok),
                        float(self.token_to_next_index(n_tok)),
                    ],
                    dtype=np.float32,
                )
                rows.append(row)
                i += 4
            else:
                # 当前位置虽然是 ROW，但后面三个 token 不合法，跳过这个 ROW
                i += 1

            if max_rows is not None and len(rows) >= max_rows:
                break

        if len(rows) == 0:
            return np.zeros((0, 3), dtype=np.float32)

        return np.stack(rows, axis=0).astype(np.float32)

    # -------------------------
    # padding
    # -------------------------
    def pad(self, tokens: Sequence[int], max_len: int) -> np.ndarray:
        tokens = np.asarray(tokens, dtype=np.int64)
        if len(tokens) > max_len:
            raise ValueError(f"token length {len(tokens)} exceeds max_len={max_len}")
        out = np.full((max_len,), self.PAD, dtype=np.int64)
        out[:len(tokens)] = tokens
        return out