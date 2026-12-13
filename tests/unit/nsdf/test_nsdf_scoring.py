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

"""nsdf/scoring.py on small hand-checked fixtures, and scorer preflight checks.

Expected numbers are worked out by hand in the comments next to each case.
"""

import json
import math

import numpy as np
import pytest
from inference_endpoint.evaluation.nsdf_scorer import NSDFReconstructionScorer
from inference_endpoint.exceptions import InputValidationError
from inference_endpoint.nsdf import scoring
from inference_endpoint.nsdf.report import score_records

from tests.nsdf_helpers import loaded_dataset
from tests.test_helpers import DummyDataLoader

TRUTH = [0.0, 1.0, 2.0, 3.0]
FORECAST = [0.5, 0.5, 2.5, 2.5]
STDDEV = [1.0, 1.0, 1.0, 1.0]


@pytest.mark.unit
def test_reconstruct_replaces_measured_sites_only():
    mean = np.array(FORECAST)
    field = scoring.reconstruct(mean, [0, 2], [9.0, 8.0])
    np.testing.assert_array_equal(field, [9.0, 0.5, 8.0, 2.5])
    np.testing.assert_array_equal(mean, FORECAST)
    np.testing.assert_array_equal(scoring.reconstruct(mean, None, None), FORECAST)


@pytest.mark.unit
def test_score_hand_checked():
    result = scoring.score(TRUTH, FORECAST, STDDEV, [0], [0.0])
    # Reconstructed field [0, .5, 2.5, 2.5]; errors [0, .5, .5, .5]:
    # rmse = sqrt(0.75 / 4) = 0.4330127; span 3 -> nrmse 0.1443376.
    assert result["rmse"] == pytest.approx(math.sqrt(0.1875))
    assert result["nrmse"] == pytest.approx(math.sqrt(0.1875) / 3)
    # One of four sites measured: unmeasured = whole / sqrt(3/4) = 0.5.
    assert result["unmeasured_rmse"] == pytest.approx(0.5)
    assert result["unmeasured_nrmse"] == pytest.approx(0.5 / 3)
    # Calibration on the raw forecast: |error| = 0.5 <= 1.96 everywhere.
    assert result["coverage_95"] == 1.0
    assert result["mean_predictive_stddev"] == 1.0
    # nlpd = 0.5 * log(2 pi) + 0.25 / 2.
    assert result["nlpd"] == pytest.approx(0.5 * math.log(2 * math.pi) + 0.125)


@pytest.mark.unit
def test_probabilistic_narrow_stddev_misses_coverage():
    # 1.96 * 0.25 = 0.49 < 0.5, so no site is covered.
    result = scoring.probabilistic(TRUTH, FORECAST, [0.25] * 4)
    assert result["coverage_95"] == 0.0
    assert result["nlpd"] == pytest.approx(
        0.5 * math.log(2 * math.pi * 0.0625) + 0.25 / (2 * 0.0625)
    )


@pytest.mark.unit
def test_probabilistic_zero_stddev_is_floored():
    result = scoring.probabilistic([1.0], [1.0], [0.0])
    assert result["nlpd"] == pytest.approx(0.5 * math.log(2 * math.pi * 1e-24))


@pytest.mark.unit
def test_unmeasured_error_when_every_site_measured():
    assert scoring.unmeasured_error(0.3, 4, 4) is None
    result = scoring.reconstruction_errors(TRUTH, FORECAST, [0, 1, 2, 3], TRUTH)
    assert result["rmse"] == 0.0
    assert result["unmeasured_rmse"] is None


@pytest.mark.unit
@pytest.mark.parametrize(
    "call",
    [
        lambda: scoring.rmse([1.0, 2.0], [1.0]),
        lambda: scoring.rmse([], []),
        lambda: scoring.rmse([[1.0]], [[1.0]]),
        lambda: scoring.rmse([np.nan], [1.0]),
        lambda: scoring.reconstruction_errors([1.0, 1.0], [1.0, 1.0], [], []),
        lambda: scoring.probabilistic([1.0], [1.0], [-1.0]),
        lambda: scoring.probabilistic([1.0], [1.0], [1.0, 1.0]),
    ],
    ids=[
        "length-mismatch",
        "empty",
        "two-dimensional",
        "nan",
        "constant-field",
        "negative-stddev",
        "stddev-shape",
    ],
)
def test_metric_input_errors(call):
    with pytest.raises(ValueError):
        call()


@pytest.mark.unit
def test_first_passages_hand_checked():
    rows = scoring.first_passages(
        [0.2, 0.06, 0.04, 0.02],
        [1, 2, 3, 4],
        [10.0, 20.0, 30.0, 40.0],
        [0.05, 0.03, 0.01],
        startup_s=15.0,
    )
    assert rows == [
        {
            "target_nrmse": 0.05,
            "reached": True,
            "measurements": 3,
            "beam_time_s": 30.0,
            "additional_beam_time_s": 15.0,
        },
        {
            "target_nrmse": 0.03,
            "reached": True,
            "measurements": 4,
            "beam_time_s": 40.0,
            "additional_beam_time_s": 25.0,
        },
        {
            "target_nrmse": 0.01,
            "reached": False,
            "measurements": None,
            "beam_time_s": None,
            "additional_beam_time_s": None,
        },
    ]
    no_clock = scoring.first_passages([0.01], [1], None)
    assert no_clock[0]["measurements"] == 1
    assert no_clock[0]["beam_time_s"] is None


@pytest.mark.unit
@pytest.mark.parametrize(
    "args, kwargs",
    [
        (([0.1, 0.2], [1], None), {}),
        (([0.1, 0.2], [2, 1], None), {}),
        (([0.1], [0], None), {}),
        (([0.1], [1.0], None), {}),
        (([0.1, 0.2], [1, 2], [5.0, 4.0]), {}),
        (([0.1], [1], [-1.0]), {}),
        (([0.1], [1], None), {"startup_s": -1.0}),
        (([np.nan], [1], None), {}),
    ],
)
def test_first_passages_rejects(args, kwargs):
    with pytest.raises(ValueError):
        scoring.first_passages(*args, **kwargs)


@pytest.mark.unit
@pytest.mark.parametrize(
    "targets", [[], [0.05, 0.05], [0], [-0.1], [True], ["0.1"], [math.inf], 0.05]
)
def test_validate_targets_rejects(targets):
    with pytest.raises(ValueError, match="nrmse_targets"):
        scoring.validate_targets(targets)


@pytest.mark.unit
def test_validate_targets_accepts_ints_and_tuples():
    assert scoring.validate_targets((1, 0.5)) == [1.0, 0.5]


def _events(nrmse: list[float]) -> list[dict]:
    return [
        {
            "nrmse": e,
            "instrument_s": 10.0 * (i + 1),
            "travel_cm": 0.5 * i,
            "serial_time_s": 11.0 * (i + 1),
        }
        for i, e in enumerate(nrmse)
    ]


@pytest.mark.unit
def test_targets_add_travel_and_serial_time():
    rows = scoring.targets(_events([0.1, 0.04, 0.02]), [0.05, 0.01])
    assert rows[0]["measurements"] == 2
    assert rows[0]["beam_time_s"] == 20.0
    assert rows[0]["travel_cm"] == 0.5
    assert rows[0]["serial_time_s"] == 22.0
    assert rows[0]["criterion"] == "retrospective first whole-map crossing"
    assert rows[1]["reached"] is False
    assert rows[1]["travel_cm"] is None and rows[1]["serial_time_s"] is None


@pytest.mark.unit
def test_spread():
    assert scoring.spread([]) is None
    assert scoring.spread([1.0, 2.0, 6.0]) == {
        "mean": 3.0,
        "median": 2.0,
        "min": 1.0,
        "max": 6.0,
    }


def _run(seed: int, status: str, final: float | None, reached: bool) -> dict:
    run = {"dataset": "m", "policy": "ivr", "specimen": "S", "seed": seed}
    if status != "completed":
        return run | {"status": status}
    return run | {
        "status": "completed",
        "final_nrmse": final,
        "algorithm_s": 2.0 * seed,
        "targets": [
            {
                "target_nrmse": 0.05,
                "reached": reached,
                "measurements": 3 if reached else None,
                "beam_time_s": 30.0 if reached else None,
                "travel_cm": 1.0 if reached else None,
            }
        ],
    }


@pytest.mark.unit
def test_summarize_hand_checked():
    runs = [
        _run(1, "completed", 0.02, True),
        _run(2, "completed", 0.06, False),
        _run(2, "failed", None, False),
    ]
    (row,) = scoring.summarize(runs, [0.05])
    assert row["planned_runs"] == 3
    assert row["completed_runs"] == 2
    assert row["failed_runs"] == 1
    assert row["distinct_seeds"] == 2
    assert row["final_nrmse"] == {
        "mean": 0.04,
        "median": 0.04,
        "min": 0.02,
        "max": 0.06,
    }
    assert row["algorithm_s"]["mean"] == 3.0
    (target,) = row["targets"]
    assert target["reached_runs"] == 1
    assert target["missed_completed_runs"] == 1
    assert target["reach_fraction_of_planned"] == pytest.approx(1 / 3)
    assert target["instrument_s_conditional_on_reaching"]["mean"] == 30.0
    assert target["exposures_conditional_on_reaching"]["mean"] == 3.0


@pytest.mark.unit
def test_summarize_groups_by_dataset_and_policy():
    runs = [
        _run(1, "completed", 0.02, True),
        _run(1, "completed", 0.02, True) | {"policy": "random"},
    ]
    rows = scoring.summarize(runs, [0.05])
    assert [(r["dataset"], r["policy"]) for r in rows] == [
        ("m", "ivr"),
        ("m", "random"),
    ]


@pytest.mark.unit
def test_score_records_needs_performance_json(tmp_path):
    with pytest.raises(FileNotFoundError, match="NSDF scan records"):
        score_records(tmp_path, np.array(TRUTH), [0.05], None)


@pytest.mark.unit
def test_score_records_marks_unreadable_forecasts_failed(tmp_path):
    base = tmp_path / "nsdf"
    scan = base / "scans" / "a"
    scan.mkdir(parents=True)
    (base / "performance.json").write_text(json.dumps({"scan_dirs": ["scans/a"]}))
    identity = {"dataset": "m", "policy": "ivr", "specimen": "S", "seed": 1}
    (scan / "summary.json").write_text(json.dumps(identity | {"status": "acquired"}))
    (scan / "events.jsonl").write_text("")
    accuracy = score_records(tmp_path, np.array(TRUTH), [0.05], 0.1)
    assert accuracy["complete"] is False
    assert accuracy["mean_final_nrmse"] is None
    assert accuracy["quality_pass"] is False
    summary = json.loads((scan / "summary.json").read_text())
    assert summary["status"] == "failed"
    assert summary["error"].startswith("Evaluation failed:")


@pytest.mark.unit
@pytest.mark.parametrize(
    "extras, match",
    [
        ({"bogus": 1}, "Unknown nsdf_reconstruction extras"),
        ({"nrmse_targets": [0.05, 0.05]}, "nrmse_targets"),
        ({"nrmse_targets": []}, "nrmse_targets"),
        ({"max_nrmse": 0}, "max_nrmse"),
        ({"max_nrmse": "0.1"}, "max_nrmse"),
    ],
)
def test_scorer_preflight_rejects(extras, match):
    with pytest.raises(InputValidationError, match=match):
        NSDFReconstructionScorer.preflight(extras)


@pytest.mark.unit
def test_scorer_preflight_accepts_defaults_and_null_gate():
    NSDFReconstructionScorer.preflight({})
    NSDFReconstructionScorer.preflight({"nrmse_targets": [0.1], "max_nrmse": None})


@pytest.mark.unit
def test_scorer_needs_an_nsdf_dataset(tmp_path):
    (tmp_path / "sample_idx_map.json").write_text(json.dumps({"performance": {}}))
    with pytest.raises(TypeError, match="NSDF scan dataset"):
        NSDFReconstructionScorer("performance", DummyDataLoader(), tmp_path)


@pytest.mark.unit
def test_scorer_rejects_single_sample_scoring(monkeypatch, tmp_path):
    (tmp_path / "sample_idx_map.json").write_text(json.dumps({"performance": {}}))
    dataset = loaded_dataset(monkeypatch, tmp_path)
    scorer = NSDFReconstructionScorer("performance", dataset, tmp_path)
    assert scorer.score_breakdown() is None
    with pytest.raises(NotImplementedError):
        scorer.score_single_sample("a", "b")
