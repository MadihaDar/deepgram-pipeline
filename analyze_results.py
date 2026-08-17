"""
Stage 3: Analyze benchmark_log.jsonl produced by a pipeline.py run.

Computes:
- Latency stats (mean, min, max, p95) for the detector
- Throughput (chunks processed per minute)
- If you tell it the true number of action items you read aloud,
  it reports how many were actually flagged (recall on the benchmark run)
"""

import json
import statistics

LOG_PATH = "./benchmark_log.jsonl"

# Update this to match whatever ground truth you used
# (e.g. 7 if you read benchmark_script.txt as-is)
TRUE_ACTION_ITEM_COUNT = 7


def main():
    entries = []
    with open(LOG_PATH, encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if line:
                entries.append(json.loads(line))

    if not entries:
        print("No entries found in log. Run pipeline.py and speak first.")
        return

    latencies = [e["detect_latency_ms"] for e in entries]
    flagged_count = sum(1 for e in entries if e["flagged"])

    print(f"=== Benchmark results ({len(entries)} chunks processed) ===\n")

    print("Latency (detector inference time per chunk):")
    print(f"  mean: {statistics.mean(latencies):.1f}ms")
    print(f"  min:  {min(latencies):.1f}ms")
    print(f"  max:  {max(latencies):.1f}ms")
    if len(latencies) >= 2:
        sorted_lat = sorted(latencies)
        p95_idx = int(len(sorted_lat) * 0.95)
        print(f"  p95:  {sorted_lat[min(p95_idx, len(sorted_lat)-1)]:.1f}ms")

    print(f"\nChunks flagged as action items: {flagged_count} / {len(entries)}")
    print(f"Expected action items (ground truth): {TRUE_ACTION_ITEM_COUNT}")
    print(
        "\nNOTE: flagged_count / true_count is NOT a valid recall or precision "
        "score whenever false positives exist — it only happens to equal recall "
        "if every flagged item is also a true positive. For an honest score, "
        "manually check the 'Flagged items' list below against your script: "
        "count matches as true positives, extra flags as false positives, and "
        "any true action item that never appears as a false negative."
    )

    print("\nFlagged items:")
    for e in entries:
        if e["flagged"]:
            print(f"  - {e['transcript']!r} -> {e['extracted']}")


if __name__ == "__main__":
    main()