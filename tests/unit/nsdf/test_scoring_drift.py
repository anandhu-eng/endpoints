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

"""Drift check: the copied NSDF code and data must match the NSDF package.

Skipped unless ``nsdf_benchmark`` is importable (it is not an endpoints
dependency). Every function copied into ``nsdf/scoring.py`` and
``nsdf/dataset.py`` is run side by side with the original on random inputs,
and the packaged ``manifest.json`` and ``beam-time.json`` are compared with the
NSDF copies.
"""

import json
from importlib.resources import files
from typing import Any

import numpy as np
import pytest
from inference_endpoint.nsdf import dataset as nsdf_dataset
from inference_endpoint.nsdf import scoring

nsdf_benchmark = pytest.importorskip("nsdf_benchmark")
ref_metrics = pytest.importorskip("nsdf_benchmark.reference.metrics")
ref_beam_time = pytest.importorskip("nsdf_benchmark.reference.beam_time")
ref_scoring = pytest.importorskip("nsdf_benchmark.evaluation.scoring")
ref_reporting = pytest.importorskip("nsdf_benchmark.evaluation.reporting")
ref_loader = pytest.importorskip(
    "nsdf_benchmark.dataset_manager.predefined.recorded_strain.loader"
)

_SEEDS = range(20)


def _same(a: Any, b: Any) -> None:
    """Exact equality, with NaN == NaN and arrays compared element-wise."""
    if isinstance(a, np.ndarray) or isinstance(b, np.ndarray):
        np.testing.assert_array_equal(a, b)
    else:
        assert json.dumps(a, sort_keys=True) == json.dumps(b, sort_keys=True)


def _field(rng: np.random.Generator) -> dict[str, Any]:
    n = int(rng.integers(5, 40))
    k = int(rng.integers(1, n + 1))
    ids = rng.choice(n, k, replace=False).tolist()
    truth = rng.normal(size=n)
    return {
        "truth": truth,
        "forecast": rng.normal(size=n),
        "stddev": np.abs(rng.normal(size=n))
        * rng.choice([0.0, 1.0], size=n, p=[0.1, 0.9]),
        "ids": ids,
        "observed": truth[ids].tolist(),
    }


@pytest.mark.unit
@pytest.mark.parametrize("seed", _SEEDS)
def test_metrics_match_reference(seed):
    f = _field(np.random.default_rng(seed))
    _same(
        scoring.reconstruct(f["forecast"], f["ids"], f["observed"]),
        ref_metrics.reconstruct(f["forecast"], f["ids"], f["observed"]),
    )
    _same(
        scoring.rmse(f["truth"], f["forecast"]),
        ref_metrics.rmse(f["truth"], f["forecast"]),
    )
    _same(
        scoring.reconstruction_errors(
            f["truth"], f["forecast"], f["ids"], f["observed"]
        ),
        ref_metrics.reconstruction_errors(
            f["truth"], f["forecast"], f["ids"], f["observed"]
        ),
    )
    _same(
        scoring.probabilistic(f["truth"], f["forecast"], f["stddev"]),
        ref_metrics.probabilistic(f["truth"], f["forecast"], f["stddev"]),
    )
    _same(
        scoring.score(f["truth"], f["forecast"], f["stddev"], f["ids"], f["observed"]),
        ref_scoring.score(
            f["truth"], f["forecast"], f["stddev"], f["ids"], f["observed"]
        ),
    )
    n = len(f["truth"])
    for measured in (0, len(f["ids"]), n):
        _same(
            scoring.unmeasured_error(0.3, measured, n),
            ref_metrics.unmeasured_error(0.3, measured, n),
        )


@pytest.mark.unit
@pytest.mark.parametrize(
    "call",
    [
        lambda m: m.rmse([1.0, 2.0], [1.0]),
        lambda m: m.rmse([], []),
        lambda m: m.rmse([np.inf], [1.0]),
        lambda m: m.reconstruction_errors([2.0, 2.0], [1.0, 1.0], [], []),
        lambda m: m.probabilistic([1.0], [1.0], [-1.0]),
    ],
)
def test_metric_errors_match_reference(call):
    with pytest.raises(ValueError) as ours:
        call(scoring)
    with pytest.raises(ValueError) as theirs:
        call(ref_metrics)
    assert str(ours.value) == str(theirs.value)


def _events(rng: np.random.Generator) -> list[dict[str, Any]]:
    n = int(rng.integers(1, 30))
    errors = np.sort(rng.uniform(0.0, 0.2, size=n))[::-1]
    clock = np.cumsum(rng.uniform(0.0, 20.0, size=n))
    return [
        {
            "nrmse": float(errors[i]),
            "instrument_s": float(clock[i]),
            "travel_cm": float(i) * 0.3,
            "serial_time_s": float(clock[i]) + 1.0,
        }
        for i in range(n)
    ]


@pytest.mark.unit
@pytest.mark.parametrize("seed", _SEEDS)
def test_beam_time_and_targets_match_reference(seed):
    rng = np.random.default_rng(seed)
    events = _events(rng)
    thresholds = sorted(
        {float(v) for v in rng.uniform(0.001, 0.2, size=3)}, reverse=True
    )
    errors = [e["nrmse"] for e in events]
    steps = np.arange(1, len(events) + 1)
    seconds = [e["instrument_s"] for e in events]
    startup = float(rng.uniform(0, 50))
    for kwargs in ({}, {"startup_s": startup}):
        _same(
            scoring.first_passages(errors, steps, seconds, thresholds, **kwargs),
            ref_beam_time.first_passages(errors, steps, seconds, thresholds, **kwargs),
        )
    _same(
        scoring.first_passages(errors, steps, None, thresholds),
        ref_beam_time.first_passages(errors, steps, None, thresholds),
    )
    _same(
        scoring.targets(events, thresholds),
        ref_scoring.targets(events, thresholds),
    )
    _same(
        scoring.validate_targets(thresholds),
        ref_beam_time.validate_targets(thresholds),
    )
    _same(scoring.DEFAULT_TARGETS, ref_beam_time.DEFAULT_TARGETS)


@pytest.mark.unit
@pytest.mark.parametrize("targets", [[], [0.1, 0.1], [0], [True], ["x"], 0.1])
def test_validate_targets_errors_match_reference(targets):
    with pytest.raises(ValueError) as ours:
        scoring.validate_targets(targets)
    with pytest.raises(ValueError) as theirs:
        ref_beam_time.validate_targets(targets)
    assert str(ours.value) == str(theirs.value)


def _runs(rng: np.random.Generator, thresholds: list[float]) -> list[dict[str, Any]]:
    runs = []
    for _ in range(int(rng.integers(1, 12))):
        run = {
            "dataset": str(rng.choice(["a", "b"])),
            "policy": str(rng.choice(["ivr", "random"])),
            "specimen": "S",
            "seed": int(rng.integers(0, 4)),
        }
        if rng.uniform() < 0.25:
            runs.append(run | {"status": "failed"})
            continue
        events = _events(rng)
        runs.append(
            run
            | {
                "status": "completed",
                "final_nrmse": events[-1]["nrmse"],
                "algorithm_s": float(rng.uniform(0, 5)),
                "targets": scoring.targets(events, thresholds),
            }
        )
    return runs


@pytest.mark.unit
@pytest.mark.parametrize("seed", _SEEDS)
def test_reporting_matches_reference(seed):
    rng = np.random.default_rng(seed)
    thresholds = [0.05, 0.03]
    runs = _runs(rng, thresholds)
    _same(
        scoring.summarize(runs, thresholds), ref_reporting.summarize(runs, thresholds)
    )
    values = rng.normal(size=int(rng.integers(0, 6))).tolist()
    _same(scoring.spread(values), ref_reporting.spread(values))


@pytest.mark.unit
@pytest.mark.parametrize("seed", _SEEDS)
def test_array_digest_matches_reference(seed):
    rng = np.random.default_rng(seed)
    n = int(rng.integers(1, 50))
    x, y = rng.normal(size=(n, 2)), rng.normal(size=n)
    assert nsdf_dataset.array_digest(x, y) == ref_loader.array_digest(x, y)


@pytest.mark.unit
@pytest.mark.parametrize("seed", [0, 17, 42, 2026, 4294967295])
def test_startup_points_match_reference(seed):
    study = pytest.importorskip("nsdf_benchmark.reference.study")
    expected = study.startup_sites(seed, 273, 8)
    ours = np.random.default_rng(seed).choice(273, 8, replace=False)
    np.testing.assert_array_equal(ours, expected)


def _endpoints_json(name: str) -> Any:
    return json.loads(
        files(nsdf_dataset.__package__).joinpath("data", name).read_text()
    )


@pytest.mark.unit
def test_manifest_matches_nsdf_copy():
    original = files(ref_loader.__package__).joinpath("manifest.json").read_text()
    assert _endpoints_json("manifest.json") == json.loads(original)


@pytest.mark.unit
def test_beam_time_profiles_match_nsdf_copy():
    original = files("nsdf_benchmark").joinpath("configs/beam-time.json").read_text()
    assert _endpoints_json("beam-time.json") == json.loads(original)
