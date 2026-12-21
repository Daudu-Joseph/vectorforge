#!/usr/bin/env python3
"""Synthetic HDF5 fixtures for the GloVe-100 extractor."""

from __future__ import annotations

import tempfile
import unittest
from pathlib import Path

import h5py
import numpy as np

from extract_glove100 import extract_slice, resolve_dimension, validate_dataset


def write_fixture(
    path: Path,
    *,
    train_dim: int = 100,
    test_dim: int = 100,
    distance: str | None = "angular",
    dimension: int | None = None,
    train_rows: int = 8,
    test_rows: int = 4,
) -> None:
    with h5py.File(path, "w") as handle:
        handle.create_dataset("train", data=np.ones((train_rows, train_dim), dtype=np.float32))
        handle.create_dataset("test", data=np.ones((test_rows, test_dim), dtype=np.float32))
        if distance is not None:
            handle.attrs["distance"] = distance
        if dimension is not None:
            handle.attrs["dimension"] = dimension


class ExtractGloveFixtures(unittest.TestCase):
    def test_missing_dimension_attribute_is_inferred(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            source = Path(tmp) / "missing.hdf5"
            out_dir = Path(tmp) / "out"
            write_fixture(source, dimension=None)
            extract_slice(source, out_dir, train_rows=8, query_rows=4)
            self.assertEqual((out_dir / "train_8x100.f32").stat().st_size, 8 * 100 * 4)
            self.assertEqual((out_dir / "queries_4x100.f32").stat().st_size, 4 * 100 * 4)

    def test_valid_dimension_attribute_is_accepted(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            source = Path(tmp) / "valid.hdf5"
            write_fixture(source, dimension=100)
            with h5py.File(source, "r") as handle:
                train, test, dimension, dim_source, distance = validate_dataset(
                    handle,
                    expected_dim=100,
                    min_train_rows=8,
                    min_query_rows=4,
                )
            self.assertEqual(dimension, 100)
            self.assertEqual(dim_source, "attribute")
            self.assertEqual(distance, "angular")
            self.assertEqual(train.shape, (8, 100))
            self.assertEqual(test.shape, (4, 100))

    def test_conflicting_dimension_attribute_is_rejected(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            source = Path(tmp) / "conflict.hdf5"
            write_fixture(source, dimension=96)
            with h5py.File(source, "r") as handle:
                with self.assertRaises(ValueError):
                    validate_dataset(
                        handle,
                        expected_dim=100,
                        min_train_rows=8,
                        min_query_rows=4,
                    )

    def test_mismatched_train_and_test_widths_are_rejected(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            source = Path(tmp) / "mismatch.hdf5"
            write_fixture(source, train_dim=100, test_dim=96, dimension=None)
            with h5py.File(source, "r") as handle:
                train = np.asarray(handle["train"])
                test = np.asarray(handle["test"])
                with self.assertRaises(ValueError):
                    resolve_dimension(handle.attrs, train, test)


if __name__ == "__main__":
    unittest.main()
