"""Purged & Embargoed Walk-Forward Time-Series Splitter.

Prevents overlapping multi-bar forward labels (`fwd_ret_H`) from leaking across
train/validation boundaries by removing `purge_bars >= H + 1` bars immediately
prior to each validation window and `embargo_bars` after validation when needed.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Iterator

import numpy as np


@dataclass(frozen=True)
class TimeFold:
    fold_id: int
    train_start_idx: int
    train_end_idx: int  # exclusive
    val_start_idx: int
    val_end_idx: int    # exclusive


class PurgedTimeSeriesSplit:
    """Expanding or rolling walk-forward splitter operating on sorted unique timestamps."""

    def __init__(
        self,
        n_splits: int = 4,
        purge_bars: int = 8,
        min_train_frac: float = 0.40,
        rolling_train_bars: int | None = None,
    ) -> None:
        if n_splits < 1:
            raise ValueError("n_splits must be >= 1")
        if purge_bars < 0:
            raise ValueError("purge_bars must be >= 0")
        self.n_splits = n_splits
        self.purge_bars = purge_bars
        self.min_train_frac = min_train_frac
        self.rolling_train_bars = rolling_train_bars

    def split(self, n_timestamps: int) -> Iterator[TimeFold]:
        min_train = max(20, int(n_timestamps * self.min_train_frac))
        rem = n_timestamps - min_train - self.purge_bars
        if rem < self.n_splits * 10:
            raise ValueError(
                f"Not enough timestamps ({n_timestamps}) for {self.n_splits} purged folds with purge={self.purge_bars}."
            )
        val_len = rem // self.n_splits
        for k in range(self.n_splits):
            val_start = min_train + self.purge_bars + k * val_len
            val_end = n_timestamps if k == self.n_splits - 1 else val_start + val_len
            train_end = val_start - self.purge_bars
            train_start = (
                max(0, train_end - self.rolling_train_bars)
                if self.rolling_train_bars is not None
                else 0
            )
            yield TimeFold(
                fold_id=k,
                train_start_idx=train_start,
                train_end_idx=train_end,
                val_start_idx=val_start,
                val_end_idx=val_end,
            )

    def split_masks(self, ts_indices: np.ndarray, n_timestamps: int) -> Iterator[tuple[int, np.ndarray, np.ndarray]]:
        for fold in self.split(n_timestamps):
            tr_mask = (ts_indices >= fold.train_start_idx) & (ts_indices < fold.train_end_idx)
            va_mask = (ts_indices >= fold.val_start_idx) & (ts_indices < fold.val_end_idx)
            yield fold.fold_id, tr_mask, va_mask
