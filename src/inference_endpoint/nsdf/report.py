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

"""Writers for the ``nsdf/`` results folder.

File names and fields follow the NSDF runner (``runner.run_trial``,
``runner.finish_trial``, ``runner.run``) so results can be compared file by
file. Two stages:

1. ``write_records`` (after the run): raw per-step events, forecasts, per-scan
   summaries and ``performance.json``.
2. ``score_records`` (from the ``nsdf_reconstruction`` scorer): adds accuracy
   metrics, then writes ``result_summary.json`` and ``accuracy_results.json``.
"""

from __future__ import annotations

import json
import logging
from pathlib import Path
from time import perf_counter
from typing import TYPE_CHECKING, Any

import numpy as np

from .scoring import score, summarize, targets

if TYPE_CHECKING:
    from .strategy import NSDFScanStrategy, ScanState

logger = logging.getLogger(__name__)

NSDF_DIR = "nsdf"
THROUGHPUT_SCOPE = (
    "closed-loop client acquisition from the first request to the last answer, "
    "including session open and close; excludes retrospective evaluation"
)


def write_json(path: Path, value: Any) -> None:
    path.write_text(json.dumps(value, indent=2, allow_nan=False) + "\n")


def _scan_dir(strategy: NSDFScanStrategy, scan: ScanState) -> str:
    return (
        f"scans/{strategy.dataset.map_name}/{strategy.dataset.config.method}/"
        f"seed{scan.seed}-repeat{scan.repeat}"
    )


def _identity(strategy: NSDFScanStrategy, scan: ScanState) -> dict[str, Any]:
    record = strategy.dataset.record
    return {
        "dataset": record["name"],
        "specimen": record["specimen"],
        "instrument": record["instrument"],
        "policy": strategy.dataset.config.method,
        "seed": scan.seed,
        "repeat": scan.repeat,
        "budget": strategy.dataset.budget,
        "data_content_sha256": record["content_sha256"],
    }


def _events(strategy: NSDFScanStrategy, scan: ScanState) -> list[dict[str, Any]]:
    """Per-step events, with sums taken in the same order as the NSDF runner."""
    x = strategy.dataset.coordinates
    assert x is not None
    profile = strategy.dataset.profile
    n_startup = len(scan.startup)
    algorithm_s = scan.initialize_s
    overhead_s = max(0.0, scan.initialize_roundtrip_s - scan.initialize_s)
    travel_cm = instrument_s = 0.0
    previous: int | None = None
    events = []
    for i, (idx, value, roundtrip_s, tell_s, predict_s, ask_s) in enumerate(scan.steps):
        computation_s = sum(t for t in (tell_s, predict_s, ask_s))
        algorithm_s += computation_s
        overhead_s += max(0.0, roundtrip_s - computation_s)
        distance = (
            0.0
            if previous is None
            else float(np.linalg.norm(x[idx] - x[previous]) / 10)
        )
        travel_cm += distance
        instrument_s += (
            profile["exposure_s"]
            + profile["settling_s"]
            + distance * profile["movement_s_per_cm"]
        )
        previous = idx
        events.append(
            {
                "step": i + 1,
                "candidate_id": idx,
                "observed_value": value,
                "initial": i < n_startup,
                "travel_cm": travel_cm,
                "exposure_s": (i + 1) * profile["exposure_s"],
                "movement_s": travel_cm * profile["movement_s_per_cm"],
                "settling_s": (i + 1) * profile["settling_s"],
                "instrument_s": instrument_s,
                "algorithm_s": algorithm_s,
                "client_overhead_s": overhead_s,
                "serial_time_s": instrument_s + algorithm_s + overhead_s,
                "roundtrip_s": roundtrip_s,
                "timing": {
                    "tell_s": tell_s,
                    "predict_s": predict_s,
                    "ask_s": ask_s,
                },
            }
        )
    return events


def _write_events(path: Path, events: list[dict[str, Any]]) -> None:
    path.write_text("".join(json.dumps(e, allow_nan=False) + "\n" for e in events))


def write_records(strategy: NSDFScanStrategy, report_dir: Path) -> None:
    """Write the raw records of every scan, then ``performance.json``."""
    base = Path(report_dir) / NSDF_DIR
    base.mkdir(parents=True, exist_ok=True)
    scan_dirs: list[str] = []
    latencies: list[float] = []
    server: dict[str, Any] | None = None
    for scan in strategy.scans:
        rel = _scan_dir(strategy, scan)
        scan_dirs.append(rel)
        folder = base / rel
        folder.mkdir(parents=True, exist_ok=True)
        identity = _identity(strategy, scan)
        events = _events(strategy, scan)
        _write_events(folder / "events.jsonl", events)
        latencies.extend(e["roundtrip_s"] for e in events)
        wall_s = (
            (scan.closed_ns - scan.started_ns) / 1e9
            if scan.started_ns and scan.closed_ns
            else 0.0
        )
        if scan.server is not None and server is None:
            server = scan.server
        if scan.status == "acquired":
            n = len(scan.steps)
            np.savez_compressed(
                folder / "forecasts.npz",
                mean=scan.forecasts[:n],
                stddev=scan.stddevs[:n],
            )
            last = events[-1]
            summary = identity | {
                "status": "acquired",
                "exposures": n,
                "acquisition_wall_s": (scan.ended_ns - scan.started_ns) / 1e9,
                "instrument_s": last["instrument_s"],
                "algorithm_s": last["algorithm_s"],
                "client_overhead_s": last["client_overhead_s"],
                "travel_cm": last["travel_cm"],
                "initialize_s": scan.initialize_s,
                "initialize_roundtrip_s": scan.initialize_roundtrip_s,
                "wall_s": wall_s,
            }
        else:
            summary = identity | {
                "status": scan.status,
                "error_kind": scan.error_kind,
                "error": scan.error,
                "exposures": len(scan.steps),
                "wall_s": wall_s,
            }
        write_json(folder / "summary.json", summary)
    if server is not None:
        write_json(base / "endpoint_system.json", server)

    acquired = sum(s.status == "acquired" for s in strategy.scans)
    failed = sum(s.status == "failed" for s in strategy.scans)
    interrupted = sum(s.status == "interrupted" for s in strategy.scans)
    first_ns, last_ns = strategy.first_issue_ns, strategy.last_answer_ns
    wall = (
        (last_ns - first_ns) / 1e9
        if first_ns is not None and last_ns is not None
        else 0.0
    )
    write_json(
        base / "performance.json",
        {
            "concurrency": strategy.concurrency,
            "elapsed_wall_s": wall,
            "completed_scans_per_s": acquired / wall if wall > 0 else 0.0,
            "acquisition_completed_runs": acquired,
            "planned_runs": len(strategy.scans),
            "failed_runs": failed,
            "interrupted_runs": interrupted,
            "request_latency_s": (
                {f"p{p}": float(np.percentile(latencies, p)) for p in (50, 90, 95)}
                if latencies
                else {}
            ),
            "throughput_scope": THROUGHPUT_SCOPE,
            "instrument_profile": strategy.dataset.profile_record,
            "scan_dirs": scan_dirs,
        },
    )
    logger.info("NSDF scan records written to %s", base)
    if failed or interrupted:
        logger.warning(
            "NSDF run: %d of %d scans failed and %d were interrupted; see %s",
            failed,
            len(strategy.scans),
            interrupted,
            base,
        )


def _finish_scan(
    folder: Path, truth: np.ndarray, thresholds: list[float]
) -> dict[str, Any]:
    """Score one scan's saved forecasts (NSDF ``runner.finish_trial``)."""
    result = json.loads((folder / "summary.json").read_text())
    if result["status"] != "acquired":
        return result
    try:
        events = [
            json.loads(line)
            for line in (folder / "events.jsonl").read_text().splitlines()
        ]
        with np.load(folder / "forecasts.npz", allow_pickle=False) as arrays:
            forecast, stddev = arrays["mean"], arrays["stddev"]
        ids: list[int] = []
        observed: list[float] = []
        evaluation_total_s = 0.0
        for i, event in enumerate(events):
            ids.append(event["candidate_id"])
            observed.append(event["observed_value"])
            start = perf_counter()
            metrics = score(truth, forecast[i], stddev[i], ids, observed)
            evaluation_s = perf_counter() - start
            evaluation_total_s += evaluation_s
            event.update(
                metrics,
                evaluation_s=evaluation_s,
                evaluation_total_s=evaluation_total_s,
            )
        _write_events(folder / "events.jsonl", events)
        result.update(
            status="completed",
            final_nrmse=events[-1]["nrmse"],
            final_rmse=events[-1]["rmse"],
            evaluation_s=evaluation_total_s,
            targets=targets(events, thresholds),
        )
    except Exception as error:  # noqa: BLE001 - recorded per scan, as in NSDF
        result.update(status="failed", error=f"Evaluation failed: {error}")
    write_json(folder / "summary.json", result)
    return result


def score_records(
    report_dir: Path,
    truth: np.ndarray,
    thresholds: list[float],
    max_nrmse: float | None,
) -> dict[str, Any]:
    """Score every scan and write ``result_summary.json`` and ``accuracy_results.json``.

    Returns the accuracy block (also written to ``accuracy_results.json``).
    """
    base = Path(report_dir) / NSDF_DIR
    performance_path = base / "performance.json"
    if not performance_path.exists():
        raise FileNotFoundError(f"NSDF scan records not found at {performance_path}")
    performance = json.loads(performance_path.read_text())
    runs = [
        _finish_scan(base / rel, truth, thresholds) for rel in performance["scan_dirs"]
    ]
    complete = [r for r in runs if r["status"] == "completed"]
    accuracy = {
        "metric": "whole_map_nrmse",
        "direction": "lower",
        "normalization": "full recorded max-minus-min",
        "physical_rmse_units": "fractional strain",
        "complete": len(complete) == len(runs),
        "completed_runs": len(complete),
        "expected_runs": len(runs),
        "max_final_nrmse": max((r["final_nrmse"] for r in complete), default=None),
        "mean_final_nrmse": (
            float(np.mean([r["final_nrmse"] for r in complete])) if complete else None
        ),
        "quality_gate": max_nrmse,
        "quality_pass": (
            None
            if max_nrmse is None
            else len(complete) == len(runs)
            and all(r["final_nrmse"] <= max_nrmse for r in complete)
        ),
        "note": "No MLCommons-approved accuracy threshold exists for this workload.",
    }
    write_json(base / "accuracy_results.json", accuracy)
    summary = {k: v for k, v in performance.items() if k != "scan_dirs"}
    summary["runs"] = runs
    summary["by_scan_policy"] = summarize(runs, thresholds)
    write_json(base / "result_summary.json", summary)
    return accuracy
