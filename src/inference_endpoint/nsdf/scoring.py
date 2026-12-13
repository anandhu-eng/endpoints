# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
# http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

"""NSDF reconstruction metrics, kept identical to the NSDF reference.

Copied from https://github.com/nsdf-fabric/nsdf-mlperf-benchmark (Apache-2.0)
at commit 3488270:

- ``reconstruct``, ``rmse``, ``unmeasured_error``, ``reconstruction_errors``,
  ``probabilistic``: ``src/nsdf_benchmark/reference/metrics.py``
- ``validate_targets``, ``first_passages``: ``src/nsdf_benchmark/reference/beam_time.py``
- ``score``, ``targets``: ``src/nsdf_benchmark/evaluation/scoring.py``
- ``spread``, ``summarize``: ``src/nsdf_benchmark/evaluation/reporting.py``

``tests/unit/nsdf/test_scoring_drift.py`` compares every function here with the
original when ``nsdf_benchmark`` is installed. Change both together.
"""

from __future__ import annotations

import math
from collections import defaultdict
from typing import Any

import numpy as np

DEFAULT_TARGETS = (0.05, 0.03)


def _pair(truth: Any, pred: Any) -> tuple[np.ndarray, np.ndarray]:
    a, b = np.asarray(truth, float), np.asarray(pred, float)
    if (
        a.ndim != 1
        or a.size == 0
        or a.shape != b.shape
        or not np.isfinite(a).all()
        or not np.isfinite(b).all()
    ):
        raise ValueError("Expected aligned finite nonempty prediction vectors")
    return a, b


def reconstruct(mean: Any, acquired_ids: Any, observed: Any) -> np.ndarray:
    """Keep measured responses at acquired sites without modifying the model forecast."""
    result = np.array(mean, dtype=float, copy=True)
    if acquired_ids is not None:
        result[acquired_ids] = observed
    return result


def rmse(truth: Any, pred: Any) -> float:
    a, b = _pair(truth, pred)
    return float(np.sqrt(np.mean((a - b) ** 2)))


def unmeasured_error(whole_error: float, measured: int, sites: int) -> float | None:
    """When acquired values replace the forecast, only unseen sites contribute to whole-map SSE."""
    remaining = 1 - measured / sites
    return float(whole_error / np.sqrt(remaining)) if remaining else None


def reconstruction_errors(
    truth: Any, forecast: Any, ids: list[int], observations: list[float]
) -> dict[str, float | None]:
    field = reconstruct(forecast, ids, observations)
    error = rmse(truth, field)
    span = float(np.ptp(truth))
    if not span:
        raise ValueError("NRMSE undefined for a constant field")
    return {
        "rmse": error,
        "nrmse": error / span,
        "unmeasured_rmse": unmeasured_error(error, len(ids), len(truth)),
        "unmeasured_nrmse": unmeasured_error(error / span, len(ids), len(truth)),
    }


def probabilistic(truth: Any, mean: Any, std: Any) -> dict[str, float]:
    a, b = _pair(truth, mean)
    s = np.asarray(std, float)
    if s.shape != a.shape or not np.isfinite(s).all() or (s < 0).any():
        raise ValueError("Invalid standard deviations")
    variance = np.maximum(s * s, 1e-24)
    return {
        "coverage_95": float(np.mean(abs(a - b) <= 1.959963984540054 * s)),
        "mean_predictive_stddev": float(s.mean()),
        "nlpd": float(
            np.mean(0.5 * np.log(2 * np.pi * variance) + (a - b) ** 2 / (2 * variance))
        ),
    }


def validate_targets(values: Any) -> list[float]:
    if (
        not isinstance(values, list | tuple)
        or not values
        or any(
            type(v) not in (int, float) or not math.isfinite(v) or v <= 0
            for v in values
        )
        or len(set(values)) != len(values)
    ):
        raise ValueError("nrmse_targets must contain distinct positive finite numbers")
    return [float(v) for v in values]


def first_passages(
    errors: Any,
    steps: Any,
    seconds: Any,
    targets: Any = DEFAULT_TARGETS,
    *,
    startup_s: float | None = None,
) -> list[dict[str, Any]]:
    """First scored crossing per target. A missing time or unreached target is null."""
    errors = np.asarray(errors, dtype=float)
    steps = np.asarray(steps)
    if errors.ndim != 1 or steps.shape != errors.shape or not np.isfinite(errors).all():
        raise ValueError("Errors and measurement counts must be aligned and finite")
    if len(steps) and (
        steps.dtype.kind not in "iu"
        or np.any(steps < 1)
        or np.any(np.diff(steps.astype(float)) <= 0)
    ):
        raise ValueError("Measurement counts must be positive and increasing")
    if seconds is not None:
        seconds = np.asarray(seconds, dtype=float)
        if (
            seconds.shape != errors.shape
            or not np.isfinite(seconds).all()
            or np.any(seconds < 0)
            or np.any(np.diff(seconds) < 0)
        ):
            raise ValueError("Beam times must be aligned and nondecreasing")
    if startup_s is not None and (not math.isfinite(startup_s) or startup_s < 0):
        raise ValueError("Invalid startup time")
    results = []
    for target in validate_targets(targets):
        crossings = np.flatnonzero(errors <= target)
        i = int(crossings[0]) if len(crossings) else None
        t = float(seconds[i]) if i is not None and seconds is not None else None
        results.append(
            {
                "target_nrmse": target,
                "reached": i is not None,
                "measurements": int(steps[i]) if i is not None else None,
                "beam_time_s": t,
                "additional_beam_time_s": (
                    max(0.0, t - startup_s)
                    if t is not None and startup_s is not None
                    else None
                ),
            }
        )
    return results


def score(
    truth: Any, forecast: Any, stddev: Any, ids: list[int], observations: list[float]
) -> dict[str, Any]:
    forecast = np.asarray(forecast, float)
    stddev = np.asarray(stddev, float)
    # Calibration is on the forecast, before acquired readings replace predictions.
    result: dict[str, Any] = probabilistic(truth, forecast, stddev)
    return result | reconstruction_errors(truth, forecast, ids, observations)


def targets(events: list[dict[str, Any]], thresholds: Any) -> list[dict[str, Any]]:
    passages = first_passages(
        [e["nrmse"] for e in events],
        np.arange(1, len(events) + 1),
        [e["instrument_s"] for e in events],
        thresholds,
    )
    for row in passages:
        idx = row["measurements"]
        event = events[idx - 1] if idx else None
        row.update(
            travel_cm=event["travel_cm"] if event else None,
            serial_time_s=event["serial_time_s"] if event else None,
            criterion="retrospective first whole-map crossing",
        )
    return passages


def spread(values: list[float]) -> dict[str, float] | None:
    if not values:
        return None
    return {
        "mean": float(np.mean(values)),
        "median": float(np.median(values)),
        "min": float(np.min(values)),
        "max": float(np.max(values)),
    }


def summarize(runs: list[dict[str, Any]], thresholds: Any) -> list[dict[str, Any]]:
    groups: defaultdict[tuple[str, str], list[dict[str, Any]]] = defaultdict(list)
    for run in runs:
        groups[run["dataset"], run["policy"]].append(run)
    rows = []
    for (dataset, policy), items in sorted(groups.items()):
        complete = [r for r in items if r["status"] == "completed"]
        passages = []
        for target in thresholds:
            known = [
                next(t for t in r["targets"] if t["target_nrmse"] == target)
                for r in complete
            ]
            reached = [t for t in known if t["reached"]]
            passages.append(
                {
                    "target_nrmse": target,
                    "reached_runs": len(reached),
                    "missed_completed_runs": len(known) - len(reached),
                    "reach_fraction_of_planned": len(reached) / len(items),
                    "instrument_s_conditional_on_reaching": spread(
                        [t["beam_time_s"] for t in reached]
                    ),
                    "exposures_conditional_on_reaching": spread(
                        [t["measurements"] for t in reached]
                    ),
                    "travel_cm_conditional_on_reaching": spread(
                        [t["travel_cm"] for t in reached]
                    ),
                }
            )
        rows.append(
            {
                "dataset": dataset,
                "policy": policy,
                "specimen": items[0]["specimen"],
                "planned_runs": len(items),
                "completed_runs": len(complete),
                "failed_runs": len(items) - len(complete),
                "distinct_seeds": len({r["seed"] for r in items}),
                "note": "Timing repeats of a seed are not independent starts; scans of one part are not independent specimens.",
                "final_nrmse": spread([r["final_nrmse"] for r in complete]),
                "algorithm_s": spread([r["algorithm_s"] for r in complete]),
                "targets": passages,
            }
        )
    return rows
