#!/usr/bin/env python3
"""Run the prioritized, bounded search-path diagnostic matrix."""

from __future__ import annotations

import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys
import time
from datetime import datetime, timezone


FIRST_FIXTURE = (
    "layout_tests::research::compressed_topk_on_fifty_thousand_classic_or_forced_planes"
)
SECOND_FIXTURE = "collector_oracle_tests::candidate_budgets_through_eight_thousand_match_the_oracle"
STREAM_SORT = "search::collector_stream_tests::buffered_streams_match_independent_sort_and_heap_at_boundaries"
STREAM_MERGE = "search::collector_stream_tests::arrival_orders_and_parallel_partitions_preserve_total_order"
LUT_HAND = "search_diagnostic_tests::hand_calculated_lut_contracts_match_their_rounding_sequences"
VNNI_HAND = "search_diagnostic_tests::hand_calculated_vnni_bias_and_canonical_scores_match"
SMALL_SCORE = "search_diagnostic_tests::diagnostic_score_references_match_small_deterministic_fixture"
KERNEL_SMOKE = "search_diagnostic_tests::diagnostic_kernel_selection_reports_the_entered_kernel_on_small_fixture"
KERNEL_STATUS = "search_diagnostic_tests::diagnostic_kernel_capability_status"
SCORE_50K = "search_diagnostic_tests::diagnostic_scores_50k_x_768_match_the_selected_kernel_contract"
SCORE_16K = "search_diagnostic_tests::diagnostic_scores_16384_x_8_match_the_selected_kernel_contract"


def sha256_lines(path: Path) -> str:
    if not path.is_file():
        return ""
    lines = [line for line in path.read_text(encoding="utf-8", errors="replace").splitlines() if line.startswith("DIAGNOSTIC_FINAL ")]
    if not lines:
        return ""
    return hashlib.sha256(("\n".join(lines) + "\n").encode()).hexdigest()


class Matrix:
    def __init__(self, binary: Path, out: Path) -> None:
        self.binary = binary
        self.out = out
        self.status_path = out / "exit-statuses.tsv"
        self.statuses: dict[str, str] = {}
        self.failures = 0
        self.started = time.monotonic()
        self.execution_deadline = self.started + 19 * 60
        self.tier_deadline = self.execution_deadline
        self.tier_name = "initialization"

        listed = subprocess.run(
            [str(binary), "--list"], capture_output=True, text=True, timeout=30, check=False
        )
        (out / "test-binary-list.txt").write_text(
            listed.stdout + listed.stderr, encoding="utf-8"
        )
        self.list_error = listed.returncode != 0
        self.test_names = {
            line.removesuffix(": test")
            for line in listed.stdout.splitlines()
            if line.endswith(": test")
        }
        if self.list_error:
            (out / "test-list-error.log").write_text(
                listed.stdout + listed.stderr, encoding="utf-8"
            )

    def record(self, label: str, result: str) -> None:
        self.statuses[label] = result
        with self.status_path.open("a", encoding="utf-8") as stream:
            stream.write(f"{label}\t{result}\n")

    def set_tier(self, name: str, minutes: int) -> None:
        self.tier_name = name
        self.tier_deadline = min(self.execution_deadline, time.monotonic() + minutes * 60)
        self.record(f"tier_{name}_allocation_minutes", str(minutes))

    def run_exact(
        self, label: str, kernel: str, workers: int, trace: bool, test_name: str
    ) -> str:
        log_path = self.out / f"{label}.log"
        if self.list_error or test_name not in self.test_names:
            log_path.write_text(f"{label} FILTER_MISSING expected={test_name}\n", encoding="utf-8")
            self.record(label, "filter_missing")
            self.failures += 1
            return "filter_missing"

        remaining = min(self.execution_deadline, self.tier_deadline) - time.monotonic()
        if remaining <= 0:
            log_path.write_text(
                f"{label} BUDGET_EXHAUSTED tier={self.tier_name} remaining_matrix_entry={test_name}\n",
                encoding="utf-8",
            )
            result = (
                "optional_incomplete_budget_exhausted"
                if self.tier_name == "tier4"
                else f"budget_exhausted_{self.tier_name}"
            )
            self.record(label, result)
            if self.tier_name != "tier4":
                self.failures += 1
            return result

        limit = min(180.0, remaining)
        env = os.environ.copy()
        env.update(
            {
                "RAYON_NUM_THREADS": str(workers),
                "TURBOVEC_DIAGNOSTIC_KERNEL": kernel,
                "TURBOVEC_DIAGNOSTIC_TRACE": "1" if trace else "0",
                "TURBOVEC_DIAGNOSTIC_RUN": "1",
            }
        )
        try:
            with log_path.open("w", encoding="utf-8") as log:
                completed = subprocess.run(
                    [str(self.binary), test_name, "--exact", "--nocapture", "--test-threads=1"],
                    stdout=log,
                    stderr=subprocess.STDOUT,
                    env=env,
                    timeout=limit,
                    check=False,
                )
            result = str(completed.returncode)
        except subprocess.TimeoutExpired:
            with log_path.open("a", encoding="utf-8") as log:
                log.write(f"\n{label} timed out after {limit:.0f} seconds\n")
            if self.tier_name == "tier4" and limit < 180:
                result = "optional_incomplete_budget_timeout"
            elif limit < 180:
                result = f"budget_timeout_{self.tier_name}"
            else:
                result = "test_timeout"

        self.record(label, result)
        if result not in {"0", "optional_incomplete_budget_timeout", "optional_incomplete_budget_exhausted"}:
            self.failures += 1
        return result

    def test_failed(self, label: str) -> bool:
        result = self.statuses.get(label, "")
        return result.isdigit() and result != "0"

    def repeat_digest(self, fixture: str) -> bool:
        first = sha256_lines(self.out / f"baseline_{fixture}_serial_repeat_1.log")
        second = sha256_lines(self.out / f"baseline_{fixture}_serial_repeat_2.log")
        self.record(f"repeat_digest_{fixture}", f"{first}:{second}")
        if not first or not second or first != second:
            with (self.out / "reproducibility.log").open("a", encoding="utf-8") as stream:
                stream.write(f"repeat digest missing or different for {fixture}: {first} != {second}\n")
            self.failures += 1
            return False
        return True

    def compare_trace_digest(self, fixture: str, baseline: str, trace: str) -> None:
        trace_status = self.statuses.get(trace, "")
        if trace_status.startswith("optional_incomplete_") or trace_status.startswith("budget_exhausted_"):
            self.record(f"trace_digest_{fixture}", f"optional_incomplete:{trace_status}")
            return
        baseline_hash = sha256_lines(self.out / f"{baseline}.log")
        trace_hash = sha256_lines(self.out / f"{trace}.log")
        if baseline_hash and baseline_hash == trace_hash:
            self.record(f"trace_digest_{fixture}", f"match:{trace_hash}")
        else:
            self.record(f"trace_digest_{fixture}", f"mismatch:{baseline_hash}:{trace_hash}")
            self.failures += 1

    def kernel_status(self, kernel: str, label: str) -> bool:
        status = self.run_exact(label, kernel, 1, False, KERNEL_STATUS)
        log = (self.out / f"{label}.log").read_text(encoding="utf-8", errors="replace")
        if "DIAGNOSTIC_KERNEL_STATUS=unsupported" in log:
            self.record(f"{label}_capability", "not_executed_unsupported")
            return False
        return status == "0"

    def save_manifest(self) -> None:
        self.record("execution_finished_utc", datetime.now(timezone.utc).isoformat())
        self.record("execution_elapsed_seconds", f"{time.monotonic() - self.started:.3f}")
        manifest = self.out / "artifact-checksums.sha256"
        files = sorted(path for path in self.out.rglob("*") if path.is_file() and path != manifest)
        with manifest.open("w", encoding="utf-8") as stream:
            for path in files:
                digest = hashlib.sha256(path.read_bytes()).hexdigest()
                stream.write(f"{digest}  {path.relative_to(self.out).as_posix()}\n")

    def run(self) -> int:
        self.out.mkdir(parents=True, exist_ok=True)
        self.status_path.write_text("", encoding="utf-8")

        self.set_tier("tier1", 8)
        self.run_exact("tier1_stream_sort_heap_reference", "auto", 1, False, STREAM_SORT)
        self.run_exact("tier1_stream_order_parallel_merge", "auto", 1, False, STREAM_MERGE)
        self.run_exact("tier1_lut_hand_example", "auto", 1, False, LUT_HAND)
        self.run_exact("tier1_vnni_hand_example", "auto", 1, False, VNNI_HAND)
        self.run_exact("tier1_small_score_smoke", "auto", 1, False, SMALL_SCORE)
        self.run_exact("tier1_kernel_smoke", "auto", 1, False, KERNEL_SMOKE)
        self.run_exact("baseline_50k_serial_repeat_1", "auto", 1, False, FIRST_FIXTURE)
        self.run_exact("baseline_16k_serial_repeat_1", "auto", 1, False, SECOND_FIXTURE)
        self.run_exact("baseline_50k_serial_repeat_2", "auto", 1, False, FIRST_FIXTURE)
        self.run_exact("baseline_16k_serial_repeat_2", "auto", 1, False, SECOND_FIXTURE)
        self.run_exact("baseline_50k_two_workers", "auto", 2, False, FIRST_FIXTURE)

        fail_50k_serial = not self.repeat_digest("50k")
        fail_16k_serial = not self.repeat_digest("16k")
        fail_50k_serial |= any(
            self.test_failed(label)
            for label in ("baseline_50k_serial_repeat_1", "baseline_50k_serial_repeat_2")
        )
        fail_50k_parallel = self.test_failed("baseline_50k_two_workers")
        fail_16k_serial |= any(
            self.test_failed(label)
            for label in ("baseline_16k_serial_repeat_1", "baseline_16k_serial_repeat_2")
        )

        self.set_tier("tier2", 5)
        if fail_50k_serial or fail_50k_parallel:
            self.run_exact("tier2_score_reference_50k", "auto", 1, False, SCORE_50K)
            if fail_50k_serial:
                self.run_exact("tier2_trace_50k_serial", "auto", 1, True, FIRST_FIXTURE)
                self.compare_trace_digest("50k-serial", "baseline_50k_serial_repeat_1", "tier2_trace_50k_serial")
            if fail_50k_parallel:
                self.run_exact("tier2_trace_50k_two_workers", "auto", 2, True, FIRST_FIXTURE)
                self.compare_trace_digest("50k-two-workers", "baseline_50k_two_workers", "tier2_trace_50k_two_workers")
        else:
            self.record("tier2_50k", "not_applicable_no_reproduced_assertion")
        if fail_16k_serial:
            self.run_exact("tier2_score_reference_16k", "auto", 1, False, SCORE_16K)
            self.run_exact("tier2_trace_16k_serial", "auto", 1, True, SECOND_FIXTURE)
            self.compare_trace_digest("16k-serial", "baseline_16k_serial_repeat_1", "tier2_trace_16k_serial")
        else:
            self.record("tier2_16k", "not_applicable_no_reproduced_assertion")

        auto_kernel = ""
        for label in ("baseline_50k_serial_repeat_1", "baseline_16k_serial_repeat_1"):
            path = self.out / f"{label}.log"
            if path.is_file():
                for line in path.read_text(encoding="utf-8", errors="replace").splitlines():
                    if line.startswith("DIAGNOSTIC_KERNEL_ENTERED="):
                        auto_kernel = line.split("=", 1)[1]
                        break
            if auto_kernel:
                break
        if auto_kernel == "avx512bw-lut":
            kernel_order = ["avx512", "scalar", "avx2", "vnni"]
        elif auto_kernel.startswith("avx512-vnni"):
            kernel_order = ["vnni", "scalar", "avx2", "avx512"]
        elif auto_kernel == "avx2-lut":
            kernel_order = ["avx2", "scalar", "avx512", "vnni"]
        else:
            kernel_order = ["scalar", "avx2", "avx512", "vnni"]

        self.set_tier("tier3", 4)
        self.record("tier3_auto_kernel", auto_kernel or "not_observed")
        supported: list[str] = []
        for kernel in kernel_order:
            status_label = f"tier3_kernel_status_{kernel}"
            if not self.kernel_status(kernel, status_label):
                continue
            supported.append(kernel)
            self.run_exact(f"tier3_score_50k_{kernel}", kernel, 1, False, SCORE_50K)
            self.run_exact(f"tier3_score_16k_{kernel}", kernel, 1, False, SCORE_16K)
            if fail_50k_serial or fail_50k_parallel:
                self.run_exact(f"tier3_original_50k_{kernel}", kernel, 1, False, FIRST_FIXTURE)
            if fail_16k_serial:
                self.run_exact(f"tier3_original_16k_{kernel}", kernel, 1, False, SECOND_FIXTURE)

        self.set_tier("tier4", 2)
        if not fail_16k_serial:
            self.run_exact("tier4_16k_two_workers", "auto", 2, False, SECOND_FIXTURE)
        else:
            self.record("tier4_16k_two_workers", "not_applicable_failure_trace_has_priority")
        if not fail_50k_serial and not fail_50k_parallel:
            self.run_exact("tier4_trace_50k_serial", "auto", 1, True, FIRST_FIXTURE)
            self.compare_trace_digest("50k-serial", "baseline_50k_serial_repeat_1", "tier4_trace_50k_serial")
        else:
            self.record("tier4_trace_50k_serial", "not_applicable_failure_trace_has_priority")
        if not fail_16k_serial:
            self.run_exact("tier4_trace_16k_serial", "auto", 1, True, SECOND_FIXTURE)
            self.compare_trace_digest("16k-serial", "baseline_16k_serial_repeat_1", "tier4_trace_16k_serial")
        else:
            self.record("tier4_trace_16k_serial", "not_applicable_failure_trace_has_priority")
        if not fail_50k_serial and not fail_50k_parallel and not fail_16k_serial:
            for kernel in kernel_order:
                if kernel not in supported:
                    self.record(f"tier4_original_50k_{kernel}", "not_executed_unsupported_or_tier3_incomplete")
                    self.record(f"tier4_original_16k_{kernel}", "not_executed_unsupported_or_tier3_incomplete")
                    continue
                self.run_exact(f"tier4_original_50k_{kernel}", kernel, 1, False, FIRST_FIXTURE)
                self.run_exact(f"tier4_original_16k_{kernel}", kernel, 1, False, SECOND_FIXTURE)
        else:
            self.record("tier4_remaining_kernel_fixture_pairs", "not_applicable_reproduction_pairs_have_priority")

        self.record("required_failures", str(self.failures))
        print("\n".join(f"{key}\t{value}" for key, value in self.statuses.items()))
        self.save_manifest()
        return 1 if self.failures else 0


def extract_binary(jsonl: Path, destination: Path) -> int:
    executables: list[str] = []
    for line in jsonl.read_text(encoding="utf-8", errors="replace").splitlines():
        try:
            item = json.loads(line)
        except json.JSONDecodeError:
            continue
        target = item.get("target", {})
        if (
            item.get("reason") == "compiler-artifact"
            and "lib" in target.get("kind", [])
            and target.get("name") == "turbovec"
            and item.get("executable")
        ):
            executables.append(item["executable"])
    if len(executables) != 1:
        print(f"expected exactly one turbovec lib test binary, found {executables!r}", file=sys.stderr)
        return 1
    destination.write_text(executables[0] + "\n", encoding="utf-8")
    print(f"test_binary={executables[0]}")
    return 0


def main() -> int:
    if len(sys.argv) >= 2 and sys.argv[1] == "extract-binary":
        if len(sys.argv) != 4:
            print("usage: search_path_diagnostic.py extract-binary COMPILE_JSONL DESTINATION", file=sys.stderr)
            return 2
        return extract_binary(Path(sys.argv[2]), Path(sys.argv[3]))
    if sys.argv[1:] == ["--plan"]:
        print("Tier 1: independent references, two serial fixture repetitions, 50k two-worker")
        print("Tier 2: failed-path references and traced replays")
        print("Tier 3: runtime-supported kernel references and failed-path replays")
        print("Tier 4: optional remaining worker, trace and kernel/fixture combinations")
        print("execution maximum=19m; job maximum=40m; artifact upload maximum=5m")
        return 0
    if len(sys.argv) != 3:
        print("usage: search_path_diagnostic.py TEST_BINARY_PATH_FILE OUTPUT_DIRECTORY", file=sys.stderr)
        return 2
    binary_path_file = Path(sys.argv[1])
    output_dir = Path(sys.argv[2])
    binary = Path(binary_path_file.read_text(encoding="utf-8").strip())
    if not binary.is_file():
        print(f"test binary does not exist: {binary}", file=sys.stderr)
        return 2
    output_dir.mkdir(parents=True, exist_ok=True)
    return Matrix(binary, output_dir).run()


if __name__ == "__main__":
    raise SystemExit(main())
