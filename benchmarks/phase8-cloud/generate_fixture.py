#!/usr/bin/env python3
"""Generate small, deterministic f32 benchmark inputs with only the stdlib."""

from __future__ import annotations

import argparse
import hashlib
import struct
from pathlib import Path

MASK64 = (1 << 64) - 1


class SplitMix64:
    def __init__(self, seed: int) -> None:
        self.state = seed & MASK64

    def next_u64(self) -> int:
        self.state = (self.state + 0x9E3779B97F4A7C15) & MASK64
        value = self.state
        value = ((value ^ (value >> 30)) * 0xBF58476D1CE4E5B9) & MASK64
        value = ((value ^ (value >> 27)) * 0x94D049BB133111EB) & MASK64
        return value ^ (value >> 31)

    def value(self) -> float:
        unit = (self.next_u64() >> 40) / float(1 << 24)
        return (2.0 * unit) - 1.0


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def write_matrix(path: Path, rows: int, dimension: int, rng: SplitMix64) -> str:
    row_struct = struct.Struct(f"<{dimension}f")
    digest = hashlib.sha256()
    with path.open("wb") as stream:
        for _ in range(rows):
            encoded = row_struct.pack(*(rng.value() for _ in range(dimension)))
            stream.write(encoded)
            digest.update(encoded)
    written_digest = digest.hexdigest()
    verified_digest = sha256_file(path)
    if written_digest != verified_digest:
        raise RuntimeError(f"post-write checksum mismatch: {path}")
    expected_length = rows * dimension * 4
    if path.stat().st_size != expected_length:
        raise RuntimeError(f"length mismatch for {path}: expected {expected_length}")
    return written_digest


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument("--manifest", required=True, type=Path)
    parser.add_argument("--rows", type=int, default=50_000)
    parser.add_argument("--queries", type=int, default=25)
    parser.add_argument("--dimension", type=int, default=768)
    parser.add_argument("--seed", type=lambda value: int(value, 0), default=0x8C_2026_1216)
    args = parser.parse_args()
    if min(args.rows, args.queries, args.dimension) <= 0:
        parser.error("rows, queries and dimension must be positive")

    args.output.mkdir(parents=True, exist_ok=True)
    args.manifest.parent.mkdir(parents=True, exist_ok=True)
    vectors_path = args.output / "vectors.f32"
    queries_path = args.output / "queries.f32"
    vectors_sha = write_matrix(
        vectors_path, args.rows, args.dimension, SplitMix64(args.seed)
    )
    query_seed = args.seed ^ 0x51A7_8EED_24C0_FFEE
    queries_sha = write_matrix(
        queries_path, args.queries, args.dimension, SplitMix64(query_seed)
    )
    args.manifest.write_text(
        "\n".join(
            [
                "generator=VectorForge Phase 8 cloud SplitMix64 fixture v1",
                f"seed=0x{args.seed:016x}",
                f"query_seed=0x{query_seed:016x}",
                "distribution=independent uniform float32 in [-1,1)",
                f"rows={args.rows}",
                f"queries={args.queries}",
                f"dimension={args.dimension}",
                f"vectors_bytes={vectors_path.stat().st_size}",
                f"queries_bytes={queries_path.stat().st_size}",
                f"vectors_sha256={vectors_sha}",
                f"queries_sha256={queries_sha}",
                "post_write_checksums=verified",
                "",
            ]
        ),
        encoding="ascii",
    )
    print(args.manifest.read_text(encoding="ascii"), end="")


if __name__ == "__main__":
    main()
