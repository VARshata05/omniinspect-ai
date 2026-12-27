"""Append-safe Parquet persistence for reviewer heatmap feedback."""

from __future__ import annotations

import os
import time
from contextlib import contextmanager
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, Iterator, List, Optional, Union

import pandas as pd
import pyarrow as pa
import pyarrow.parquet as pq

_REPO_ROOT = Path(__file__).resolve().parent.parent.parent

FEEDBACK_COLUMNS: List[str] = [
    "image_id",
    "quadrant_idx",
    "row",
    "col",
    "label",
    "timestamp",
    "reviewer_id",
    "split",
    "is_simulated",
]

FEEDBACK_SCHEMA = pa.schema(
    [
        pa.field("image_id", pa.string()),
        pa.field("quadrant_idx", pa.int32()),
        pa.field("row", pa.int32()),
        pa.field("col", pa.int32()),
        pa.field("label", pa.int32()),
        pa.field("timestamp", pa.string()),
        pa.field("reviewer_id", pa.string()),
        pa.field("split", pa.string()),
        pa.field("is_simulated", pa.bool_()),
    ]
)

VALID_LABELS = {-1, 0, 1}


@contextmanager
def _file_lock(lock_path: Path, timeout_seconds: float = 10.0) -> Iterator[None]:
    """Cross-platform exclusive lockfile context manager for safe concurrent appends."""
    lock_path.parent.mkdir(parents=True, exist_ok=True)
    deadline = time.monotonic() + timeout_seconds
    fd: Optional[int] = None

    while True:
        try:
            fd = os.open(str(lock_path), os.O_CREAT | os.O_EXCL | os.O_RDWR)
            os.write(fd, str(os.getpid()).encode("ascii"))
            break
        except FileExistsError:
            if time.monotonic() >= deadline:
                raise TimeoutError(f"Timed out waiting for feedback lock: {lock_path}")
            time.sleep(0.02)

    try:
        yield
    finally:
        if fd is not None:
            os.close(fd)
        try:
            lock_path.unlink(missing_ok=True)
        except OSError:
            pass


class FeedbackStore:
    """Append-safe Parquet feedback store tolerant of missing files."""

    def __init__(
        self,
        store_path: Union[str, Path] = "data/feedback/feedback.parquet",
        grid_size: int = 4,
    ) -> None:
        p = Path(store_path)
        self.store_path: Path = p if p.is_absolute() else (_REPO_ROOT / p)
        self.grid_size: int = int(grid_size)

    def empty_frame(self) -> pd.DataFrame:
        """Return an empty DataFrame matching the canonical feedback schema."""
        return pd.DataFrame(
            {
                "image_id": pd.Series(dtype="object"),
                "quadrant_idx": pd.Series(dtype="int32"),
                "row": pd.Series(dtype="int32"),
                "col": pd.Series(dtype="int32"),
                "label": pd.Series(dtype="int32"),
                "timestamp": pd.Series(dtype="object"),
                "reviewer_id": pd.Series(dtype="object"),
                "split": pd.Series(dtype="object"),
                "is_simulated": pd.Series(dtype="bool"),
            }
        )

    def load(self) -> pd.DataFrame:
        """Load all stored feedback records, returning an empty DataFrame if file is missing."""
        if not self.store_path.exists():
            return self.empty_frame()
        table = pq.read_table(str(self.store_path))
        df = table.to_pandas()
        if df.empty:
            return self.empty_frame()
        return df

    def get_metadata(self) -> Dict[str, str]:
        """Read Parquet key-value metadata if the store file exists."""
        if not self.store_path.exists():
            return {}
        schema = pq.read_schema(str(self.store_path))
        raw = schema.metadata or {}
        return {
            k.decode("utf-8", errors="replace"): v.decode("utf-8", errors="replace")
            for k, v in raw.items()
        }

    def _normalize_records(
        self,
        records: Union[List[Dict[str, Any]], pd.DataFrame],
        is_simulated: Optional[bool] = None,
    ) -> pd.DataFrame:
        df = records.copy() if isinstance(records, pd.DataFrame) else pd.DataFrame(records)
        if df.empty:
            return self.empty_frame()

        now_iso = datetime.now(timezone.utc).isoformat()
        n_q = self.grid_size * self.grid_size

        if "quadrant_idx" not in df.columns:
            if "row" in df.columns and "col" in df.columns:
                df["quadrant_idx"] = df["row"].astype(int) * self.grid_size + df["col"].astype(int)
            else:
                raise ValueError("Feedback records must include 'quadrant_idx' or ('row', 'col').")

        if "row" not in df.columns:
            df["row"] = df["quadrant_idx"].astype(int) // self.grid_size
        if "col" not in df.columns:
            df["col"] = df["quadrant_idx"].astype(int) % self.grid_size

        if "timestamp" not in df.columns:
            df["timestamp"] = now_iso
        else:
            df["timestamp"] = df["timestamp"].fillna(now_iso).astype(str)

        if "reviewer_id" not in df.columns:
            df["reviewer_id"] = "anonymous"
        else:
            df["reviewer_id"] = df["reviewer_id"].fillna("anonymous").astype(str)

        if "split" not in df.columns:
            df["split"] = "review"
        else:
            df["split"] = df["split"].fillna("review").astype(str)

        if is_simulated is not None:
            df["is_simulated"] = bool(is_simulated)
        elif "is_simulated" not in df.columns:
            df["is_simulated"] = False
        else:
            df["is_simulated"] = df["is_simulated"].fillna(False).astype(bool)

        df["image_id"] = df["image_id"].astype(str)
        df["quadrant_idx"] = df["quadrant_idx"].astype("int32")
        df["row"] = df["row"].astype("int32")
        df["col"] = df["col"].astype("int32")
        df["label"] = df["label"].astype("int32")

        if not df["label"].isin(VALID_LABELS).all():
            bad = sorted(set(df["label"].tolist()) - VALID_LABELS)
            raise ValueError(f"Invalid feedback labels {bad}; allowed values are -1, 0, 1.")

        if not ((df["quadrant_idx"] >= 0) & (df["quadrant_idx"] < n_q)).all():
            raise ValueError(f"quadrant_idx must be in [0, {n_q - 1}].")

        return df[FEEDBACK_COLUMNS]

    def append(
        self,
        records: Union[List[Dict[str, Any]], pd.DataFrame],
        is_simulated: Optional[bool] = None,
        extra_metadata: Optional[Dict[str, str]] = None,
    ) -> int:
        """Append feedback records safely using an exclusive lock and atomic file replacement."""
        new_df = self._normalize_records(records, is_simulated=is_simulated)
        if new_df.empty:
            return 0

        self.store_path.parent.mkdir(parents=True, exist_ok=True)
        lock_path = self.store_path.with_suffix(self.store_path.suffix + ".lock")

        with _file_lock(lock_path):
            if self.store_path.exists():
                existing = self.load()
                combined = pd.concat([existing, new_df], ignore_index=True)
            else:
                combined = new_df

            sim_flags = set(combined["is_simulated"].astype(bool).tolist())
            if sim_flags == {True}:
                sim_state = "true"
            elif sim_flags == {False}:
                sim_state = "false"
            else:
                sim_state = "mixed"

            meta: Dict[bytes, bytes] = {
                b"is_simulated": sim_state.encode("utf-8"),
                b"grid_size": str(self.grid_size).encode("utf-8"),
            }
            if extra_metadata:
                for k, v in extra_metadata.items():
                    meta[str(k).encode("utf-8")] = str(v).encode("utf-8")

            schema_with_meta = FEEDBACK_SCHEMA.with_metadata(meta)
            table = pa.Table.from_pandas(combined, schema=schema_with_meta, preserve_index=False)

            tmp_path = self.store_path.with_name(f"{self.store_path.stem}.tmp.{os.getpid()}.parquet")
            pq.write_table(table, str(tmp_path), compression="snappy")
            os.replace(str(tmp_path), str(self.store_path))

        return len(new_df)
