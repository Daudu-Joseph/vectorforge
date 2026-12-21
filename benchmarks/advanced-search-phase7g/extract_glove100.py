#!/usr/bin/env python3
"""Extract the Phase 7J GloVe-100 slice from the ANN-Benchmarks HDF5 file."""

from __future__ import annotations

import sys
from pathlib import Path

import h5py
import numpy as np

TRAIN_ROWS = 50_000
QUERY_ROWS = 100
RAW_DIM = 100


def _decode_attr(value: object) -> str:
    if isinstance(value, bytes):
        return value.decode("utf-8")
    return str(value)


def matrix_width(name: str, array: np.ndarray) -> int:
    if array.ndim != 2:
        raise ValueError(f"{name} is not a 2-d matrix")
    if array.shape[0] <= 0 or array.shape[1] <= 0:
        raise ValueError(f"{name} has an empty axis")
    return int(array.shape[1])


def resolve_dimension(attrs: h5py.AttributeManager, train: np.ndarray, test: np.ndarray) -> tuple[int, str]:
    train_dim = matrix_width("train", train)
    test_dim = matrix_width("test", test)
    if train_dim != test_dim:
        raise ValueError("train and test dimensions differ")
    inferred = train_dim
    if "dimension" not in attrs:
        return inferred, "inferred_from_matrix_width"
    declared = int(attrs["dimension"])
    if declared != inferred:
        raise ValueError("declared dimension does not match matrix width")
    return declared, "attribute"


def validate_dataset(
    handle: h5py.File,
    *,
    expected_dim: int,
    min_train_rows: int,
    min_query_rows: int,
) -> tuple[np.ndarray, np.ndarray, int, str, str]:
    distance = _decode_attr(handle.attrs.get("distance", ""))
    train = np.asarray(handle["train"], dtype=np.float32)
    test = np.asarray(handle["test"], dtype=np.float32)
    dimension, source = resolve_dimension(handle.attrs, train, test)
    if distance != "angular":
        raise ValueError("unexpected_distance")
    if dimension != expected_dim:
        raise ValueError("unexpected_dimension")
    if train.shape[0] < min_train_rows or test.shape[0] < min_query_rows:
        raise ValueError("unexpected_row_count")
    if not np.isfinite(train).all() or not np.isfinite(test).all():
        raise ValueError("non_finite_vector")
    return train, test, dimension, source, distance


def extract_slice(
    source: Path,
    out_dir: Path,
    *,
    train_rows: int = TRAIN_ROWS,
    query_rows: int = QUERY_ROWS,
    expected_dim: int = RAW_DIM,
) -> None:
    out_dir.mkdir(parents=True, exist_ok=True)
    with h5py.File(source, "r") as handle:
        train, test, dimension, dim_source, distance = validate_dataset(
            handle,
            expected_dim=expected_dim,
            min_train_rows=train_rows,
            min_query_rows=query_rows,
        )
        print(f"hdf5_distance={distance}")
        print(f"hdf5_dimension={dimension}")
        print(f"hdf5_dimension_source={dim_source}")
        print(f"hdf5_train_shape={train.shape[0]}x{train.shape[1]}")
        print(f"hdf5_test_shape={test.shape[0]}x{test.shape[1]}")
        train_slice = np.ascontiguousarray(train[:train_rows], dtype="<f4")
        query_slice = np.ascontiguousarray(test[:query_rows], dtype="<f4")
    train_slice.tofile(out_dir / f"train_{train_rows}x{expected_dim}.f32")
    query_slice.tofile(out_dir / f"queries_{query_rows}x{expected_dim}.f32")
    print(f"extract_train_bytes={train_slice.nbytes}")
    print(f"extract_query_bytes={query_slice.nbytes}")
    print("extract=complete")


def main() -> int:
    if len(sys.argv) != 3:
        print("usage: extract_glove100.py <hdf5> <out_dir>", file=sys.stderr)
        return 2
    try:
        extract_slice(Path(sys.argv[1]), Path(sys.argv[2]))
    except ValueError as err:
        reason = str(err)
        if reason in {
            "unexpected_distance",
            "unexpected_dimension",
            "unexpected_row_count",
            "non_finite_vector",
        }:
            print(f"stop,reason={reason}")
        else:
            print(f"stop,reason=malformed_dataset detail={reason}")
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
