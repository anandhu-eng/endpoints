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

"""Config rules for NSDF closed-loop runs (NSDFConfig and BenchmarkConfig)."""

from typing import Any

import pytest
from inference_endpoint.config.schema import (
    AccuracyConfig,
    BenchmarkConfig,
    Dataset,
    DatasetType,
    EndpointConfig,
    LoadPattern,
    LoadPatternType,
    ModelParams,
    NSDFConfig,
    OutputCachingTestConfig,
    RuntimeConfig,
    ScorerMethod,
    Settings,
    SubmissionReference,
    TestType,
    WarmupConfig,
)
from inference_endpoint.core.types import APIType
from inference_endpoint.endpoint_client.config import HTTPClientConfig
from pydantic import ValidationError


def _dataset(**overrides: Any) -> Dataset:
    values: dict[str, Any] = {
        "name": "chess-a2-1",
        "path": "map.npz",
        "nsdf": NSDFConfig(seeds=(1, 2), budget=4, initial_points=2),
        "accuracy_config": AccuracyConfig(eval_method=ScorerMethod.NSDF_RECONSTRUCTION),
    }
    values.update(overrides)
    return Dataset(**values)


def _settings(**overrides: Any) -> Settings:
    values: dict[str, Any] = {
        "load_pattern": LoadPattern(
            type=LoadPatternType.CLOSED_LOOP, target_concurrency=2
        ),
        "client": HTTPClientConfig(
            num_workers=1, warmup_connections=0, max_connections=4
        ),
        "warmup": WarmupConfig(enabled=False),
    }
    values.update(overrides)
    return Settings(**values)


def _config(**overrides: Any) -> BenchmarkConfig:
    values: dict[str, Any] = {
        "type": TestType.ONLINE,
        "endpoint_config": EndpointConfig(
            endpoints=["http://localhost:1"], api_type=APIType.NSDF_SCAN
        ),
        "model_params": ModelParams(name="nsdf"),
        "datasets": [_dataset()],
        "settings": _settings(),
    }
    values.update(overrides)
    return BenchmarkConfig(**values)


@pytest.mark.unit
def test_valid_nsdf_config():
    config = _config()
    assert config.settings.load_pattern.type == LoadPatternType.CLOSED_LOOP
    nsdf = config.datasets[0].nsdf
    assert nsdf is not None
    assert nsdf.track == "reference"
    assert nsdf.method == "ivr"
    assert (nsdf.length_scale, nsdf.alpha) == (0.2, 0.1)
    assert "closed_loop" in str(config.settings.load_pattern)


@pytest.mark.unit
def test_nsdf_config_defaults_are_valid():
    nsdf = NSDFConfig()
    assert len(nsdf.seeds) == 10
    assert nsdf.budget == 64
    assert NSDFConfig(budget="all", initial_points=500).budget == "all"


@pytest.mark.unit
def test_int_values_are_accepted_for_float_fields():
    nsdf = NSDFConfig(
        track="research", alpha=1, step_timeout_s=5, instrument_profile=_PROFILE_INT
    )
    assert nsdf.alpha == 1.0
    assert nsdf.instrument_profile is not None
    assert nsdf.instrument_profile.exposure_s == 10.0


@pytest.mark.unit
def test_research_track_accepts_other_kernel():
    nsdf = NSDFConfig(track="research", length_scale=0.5, alpha=0.01)
    assert nsdf.length_scale == 0.5


_PROFILE_INT = {"status": "estimated", "exposure_s": 10, "movement_s_per_cm": 2}
_PROFILE = {"status": "estimated", "exposure_s": 1.0, "movement_s_per_cm": 1.0}


@pytest.mark.unit
@pytest.mark.parametrize(
    "kwargs, match",
    [
        ({"seeds": (1, 1)}, "distinct"),
        ({"seeds": (-1,)}, r"\[0, 4294967295\]"),
        ({"seeds": (2**32,)}, r"\[0, 4294967295\]"),
        ({"seeds": ()}, "at least 1"),
        ({"seeds": (True,)}, "valid integer"),
        ({"seeds": (1.0,)}, "valid integer"),
        ({"budget": 3, "initial_points": 4}, "initial_points <= budget"),
        ({"initial_points": 0}, "greater than or equal to 1"),
        ({"length_scale": 0.3}, "track=reference"),
        ({"alpha": 0.2}, "track=reference"),
        ({"length_scale": 0.0, "track": "research"}, "greater than 0"),
        ({"repeats": 0}, "greater than or equal to 1"),
        ({"step_timeout_s": 0}, "greater than 0"),
        ({"method": "magic"}, "method"),
        ({"budget": "most"}, "budget"),
        ({"unknown": 1}, "Extra inputs"),
        ({"budget": True}, "budget"),
        ({"budget": "8"}, "budget"),
        ({"repeats": True}, "valid integer"),
        ({"initial_points": 2.0}, "valid integer"),
        ({"alpha": float("inf"), "track": "research"}, "finite"),
        ({"step_timeout_s": float("inf")}, "finite"),
        ({"alpha": True, "track": "research"}, "valid number"),
        ({"alpha": "0.5", "track": "research"}, "valid number"),
        ({"step_timeout_s": True}, "valid number"),
        (
            {"instrument_profile": {**_PROFILE, "exposure_s": True}},
            "valid number",
        ),
        (
            {"instrument_profile": {**_PROFILE, "movement_s_per_cm": "1.5"}},
            "valid number",
        ),
        (
            {"instrument_profile": {"exposure_s": 1, "movement_s_per_cm": 1}},
            "status",
        ),
        (
            {"instrument_profile": {**_PROFILE, "exposure_s": 0}},
            "greater than 0",
        ),
        (
            {"instrument_profile": {**_PROFILE, "movement_s_per_cm": -1}},
            "greater than or equal to 0",
        ),
        (
            {"instrument_profile": {**_PROFILE, "exposure_s": float("nan")}},
            "finite",
        ),
        ({"instrument_profile": {**_PROFILE, "status": "guess"}}, "status"),
        ({"instrument_profile": {**_PROFILE, "exposure": 1}}, "Extra inputs"),
    ],
)
def test_nsdf_block_rejects(kwargs, match):
    with pytest.raises(ValidationError, match=match):
        NSDFConfig(**kwargs)


@pytest.mark.unit
def test_closed_loop_requires_concurrency():
    with pytest.raises(
        ValidationError, match="closed_loop requires load_pattern.target_concurrency"
    ):
        LoadPattern(type=LoadPatternType.CLOSED_LOOP)


_TOGETHER = "must be used together"


@pytest.mark.unit
@pytest.mark.parametrize(
    "overrides, match",
    [
        ({"datasets": [_dataset(nsdf=None)]}, _TOGETHER),
        (
            {
                "settings": _settings(
                    load_pattern=LoadPattern(
                        type=LoadPatternType.CONCURRENCY, target_concurrency=2
                    )
                )
            },
            _TOGETHER,
        ),
        (
            {"datasets": [_dataset(), _dataset(name="chess-d1-2")]},
            "exactly one dataset",
        ),
        (
            {"datasets": [_dataset(type=DatasetType.ACCURACY)]},
            "plain performance dataset",
        ),
        ({"datasets": [_dataset(accuracy_config=None)]}, "nsdf_reconstruction"),
        (
            {
                "datasets": [
                    _dataset(
                        accuracy_config=AccuracyConfig(
                            eval_method=ScorerMethod.PASS_AT_1
                        )
                    )
                ]
            },
            "nsdf_reconstruction",
        ),
        (
            {
                "endpoint_config": EndpointConfig(
                    endpoints=["http://localhost:1"], api_type=APIType.OPENAI
                )
            },
            "requires api_type=nsdf_scan",
        ),
        (
            {
                "endpoint_config": EndpointConfig(
                    endpoints=["http://localhost:1", "http://localhost:2"],
                    api_type=APIType.NSDF_SCAN,
                )
            },
            "exactly one endpoint URL",
        ),
        (
            {
                "settings": _settings(
                    client=HTTPClientConfig(
                        num_workers=2, warmup_connections=0, max_connections=4
                    )
                )
            },
            "num_workers=1",
        ),
        (
            {
                "settings": _settings(
                    client=HTTPClientConfig(
                        num_workers=1, warmup_connections=0, max_connections=1
                    )
                )
            },
            "max_connections >= target_concurrency",
        ),
        ({"settings": _settings(warmup=WarmupConfig(enabled=True))}, "Warmup"),
        (
            {"settings": _settings(runtime=RuntimeConfig(n_samples_to_issue=10))},
            "n_samples_to_issue",
        ),
        (
            {"settings": _settings(runtime=RuntimeConfig(max_issue_duration_ms=10))},
            "n_samples_to_issue",
        ),
        (
            {
                "submission_ref": SubmissionReference(
                    model="nsdf", ruleset="mlperf-inference-v5.1"
                )
            },
            "submission_ref and audit",
        ),
        (
            {"audit": OutputCachingTestConfig(test="output_caching_test", samples=4)},
            "submission_ref and audit",
        ),
    ],
    ids=[
        "closed-loop-without-nsdf",
        "nsdf-without-closed-loop",
        "two-datasets",
        "accuracy-dataset",
        "no-accuracy-config",
        "wrong-eval-method",
        "wrong-api-type",
        "two-endpoints",
        "two-workers",
        "too-few-connections",
        "warmup-on",
        "n-samples-set",
        "max-duration-set",
        "submission-ref",
        "audit",
    ],
)
def test_nsdf_run_rejects(overrides, match):
    with pytest.raises(ValidationError, match=match):
        _config(**overrides)
