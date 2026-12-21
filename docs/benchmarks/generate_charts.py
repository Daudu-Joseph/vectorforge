"""Generate small, dependency-free SVG figures from archived benchmark rows."""

from __future__ import annotations

import csv
import html
import statistics
from pathlib import Path

ROOT = Path(__file__).resolve().parent
OUT = ROOT / "charts"
CSV = ROOT / "run-50678640229" / "measurements.csv"


def bar_chart(filename: str, title: str, subtitle: str, rows: list[tuple[str, float]], unit: str) -> None:
    width, left, right, top, row_h = 820, 270, 70, 78, 34
    height = top + len(rows) * row_h + 54
    maximum = max(value for _, value in rows) or 1
    plot_w = width - left - right
    pieces = [
        f'<svg xmlns="http://www.w3.org/2000/svg" width="{width}" height="{height}" viewBox="0 0 {width} {height}">',
        '<rect width="100%" height="100%" fill="#fff"/>',
        f'<text x="24" y="34" font-size="22" font-family="sans-serif" font-weight="700">{html.escape(title)}</text>',
        f'<text x="24" y="57" font-size="12" font-family="sans-serif" fill="#555">{html.escape(subtitle)}</text>',
    ]
    for tick in range(5):
        value = maximum * tick / 4
        x = left + plot_w * tick / 4
        pieces.append(f'<line x1="{x:.1f}" y1="{top-8}" x2="{x:.1f}" y2="{top+len(rows)*row_h-8}" stroke="#ddd"/>')
        pieces.append(f'<text x="{x:.1f}" y="{height-18}" font-size="11" text-anchor="middle" font-family="sans-serif" fill="#444">{value:.3g}</text>')
    for i, (label, value) in enumerate(rows):
        y = top + i * row_h
        bar = plot_w * value / maximum
        pieces.append(f'<text x="{left-10}" y="{y+16}" font-size="12" text-anchor="end" font-family="sans-serif">{html.escape(label)}</text>')
        pieces.append(f'<rect x="{left}" y="{y}" width="{bar:.1f}" height="21" rx="2" fill="#356a9a"/>')
        pieces.append(f'<text x="{left+bar+7:.1f}" y="{y+15}" font-size="11" font-family="sans-serif" fill="#222">{value:.3g} {html.escape(unit)}</text>')
    pieces.append(f'<text x="{left+plot_w/2:.1f}" y="{height-4}" font-size="11" text-anchor="middle" font-family="sans-serif" fill="#444">{html.escape(unit)}</text>')
    pieces.append('</svg>')
    (OUT / filename).write_text("\n".join(pieces), encoding="utf-8")


def median(rows: list[dict[str, str]], field: str) -> float:
    return statistics.median(float(row[field]) for row in rows)


def final_rows(scenario: str, field: str) -> list[tuple[str, float]]:
    with CSV.open(newline="", encoding="utf-8") as stream:
        rows = list(csv.DictReader(stream))
    policies = ["Fast-200", "Standard-500", "ForgePrecision-2000", "ForgePrecision-3000", "ForgeExact"]
    return [(policy, median([r for r in rows if r["scenario"] == scenario and r["policy"] == policy], field)) for policy in policies]


def main() -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    bar_chart("final-policy-clustered-p50.svg", "Clustered fixture: median p50", "Run 50678640229; three rounds; same generated fixture", final_rows("clustered", "p50_ms"), "ms")
    bar_chart("final-policy-clustered-recall.svg", "Clustered fixture: measured recall@10", "Run 50678640229; not a guarantee for other data", final_rows("clustered", "recall_at_10"), "recall")
    bar_chart("candidate-budget-near-p50.svg", "Near fixture: p50 by search policy", "Candidate budget and search policy are shown in the labels", final_rows("near", "p50_ms"), "ms")
    bar_chart("candidate-budget-near-recall.svg", "Near fixture: recall@10 by search policy", "Run 50678640229; generated near-duplicate fixture", final_rows("near", "recall_at_10"), "recall")
    bar_chart("historical-disk-p50.svg", "Historical search: disk-backed p50", "Run 50678640229; exact and approximate policies; three rounds", final_rows("history-disk", "p50_ms"), "ms")
    bar_chart("historical-prepared-p50.svg", "Historical search: prepared p50", "Prepared version is held in memory; not the disk-backed path", final_rows("history-prepared", "p50_ms"), "ms")
    bar_chart("cross-version-storage-reduction.svg", "Shared storage reduction by changed rows", "Ten versions, dimension 768; 100% replacement was 2.08% larger", [("0% changed", 88.62), ("1% changed", 87.72), ("10% changed", 79.55), ("25% changed", 65.95), ("50% changed", 43.27)], "% smaller")
    bar_chart("packed-storage-deduplication.svg", "Packed snapshot size reduction by duplicate rate", "50,000 × 768; 0% duplicates made packed 1.17% larger", [("25% duplicates", 24.03), ("50% duplicates", 49.22), ("90% duplicates", 89.53), ("99% duplicates", 98.60)], "% smaller")
    bar_chart("historical-object-read.svg", "Historical object access time", "50,000 objects Ã— 768; warm-run medians; methods differ", [("Direct object read", 0.0865), ("Whole segment read", 2381.974)], "ms")
    bar_chart("candidate-collector-p50.svg", "Collector p50 at candidate budget 8,000", "50,000 Ã— 768 clustered; AVX2; eight queries; production heap vs research buffer", [("Production heap", 152.107), ("Research buffered", 5.763)], "ms")
    bar_chart("quantization-clustered-p50.svg", "Quantized scorer recall-path latency", "Phase 7D clustered 50k; separate one-runner cohort; end-to-end p50", [("Faithful 4-bit AVX2", 14.104), ("4-bit int16", 18.710), ("8-bit AVX2", 14.670), ("8-bit AVX-512", 14.851), ("Exact f64", 53.650)], "ms")
    bar_chart("quantization-clustered-recall.svg", "Quantized scorer measured recall@10", "Phase 7D clustered 50k; score precision is not implied by recall", [("Phase 6 internal", 0.737), ("Upstream TurboVec", 0.737), ("Faithful 4-bit AVX2", 0.965), ("4-bit int16", 0.965), ("8-bit AVX2", 1.0), ("8-bit AVX-512", 1.0), ("Exact f64", 1.0)], "recall")
    bar_chart("index-construction-time.svg", "Index construction time by final fixture path", "Run 50678640229; three rounds summarized by median; same index family", [("Spread", 616.301), ("Clustered", 617.129), ("Near", 616.180), ("Historical", 851.629)], "ms")
    bar_chart("memory-rss.svg", "Process peak RSS observations", "Separate workloads; do not read as a matched memory comparison", [("Final benchmark run", 1350916), ("Phase 7F exact f64", 308308), ("Phase 7F Phase 6", 784060), ("Phase 7F D faithful 4-bit", 626652), ("Phase 7F B 8-bit", 626464)], "kB")


if __name__ == "__main__":
    main()

