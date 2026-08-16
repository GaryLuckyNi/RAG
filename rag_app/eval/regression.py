from __future__ import annotations

import json
from pathlib import Path


def compare_metric_summaries(
    current: dict[str, float | int],
    baseline: dict[str, float | int],
    tolerance: float = 0.0,
) -> dict[str, dict[str, float | str]]:
    comparison: dict[str, dict[str, float | str]] = {}
    for metric, baseline_value in baseline.items():
        if metric not in current:
            continue
        current_value = float(current[metric])
        previous_value = float(baseline_value)
        delta = current_value - previous_value
        if delta < -tolerance:
            status = "regressed"
        elif delta > tolerance:
            status = "improved"
        else:
            status = "unchanged"
        comparison[metric] = {
            "current": current_value,
            "baseline": previous_value,
            "delta": delta,
            "status": status,
        }
    return comparison


def load_baseline_summary(path: Path | str) -> dict[str, float]:
    payload = json.loads(Path(path).read_text(encoding="utf-8"))
    summary = payload.get("summary", {})
    return {key: float(value) for key, value in summary.items() if isinstance(value, int | float)}


def has_regressions(comparison: dict[str, dict[str, float | str]]) -> bool:
    return any(item.get("status") == "regressed" for item in comparison.values())
