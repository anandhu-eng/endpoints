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

"""How execute.py wires the NSDF strategy: setup, callbacks and the records hook."""

from pathlib import Path
from typing import Any

import pytest
from inference_endpoint.commands.benchmark.execute import (
    ResponseCollector,
    _build_nsdf_strategy,
    _wire_on_sample_complete,
    _write_strategy_records,
    setup_benchmark,
)
from inference_endpoint.config.schema import BenchmarkConfig, TestMode
from inference_endpoint.core.types import ErrorData, QueryResult
from inference_endpoint.nsdf.dataset import NSDFScanDataset
from inference_endpoint.nsdf.strategy import NSDFScanStrategy

from tests.nsdf_helpers import MAP_NAME, install_map, loaded_dataset

_CHAR = Path(__file__).resolve().parents[2] / "assets/tokenizers/char_chat"


def _config(map_path: Path, report_dir: Path) -> BenchmarkConfig:
    return BenchmarkConfig.model_validate(
        {
            "type": "online",
            "model_params": {"name": str(_CHAR)},
            "endpoint_config": {
                "endpoints": ["http://localhost:1"],
                "api_type": "nsdf_scan",
            },
            "datasets": [
                {
                    "name": MAP_NAME,
                    "path": str(map_path),
                    "nsdf": {"seeds": [1, 2, 3], "budget": 4, "initial_points": 2},
                    "accuracy_config": {"eval_method": "nsdf_reconstruction"},
                }
            ],
            "settings": {
                "load_pattern": {"type": "closed_loop", "target_concurrency": 2},
                "client": {
                    "num_workers": 1,
                    "warmup_connections": 0,
                    "max_connections": 4,
                },
                "warmup": {"enabled": False},
            },
            "report_dir": str(report_dir),
            "enable_cpu_affinity": False,
        }
    )


@pytest.mark.unit
def test_setup_sets_issue_count_to_request_bound(monkeypatch, tmp_path):
    map_path = install_map(monkeypatch, tmp_path / "map.npz")
    ctx = setup_benchmark(_config(map_path, tmp_path / "report"), TestMode.PERF)
    assert isinstance(ctx.dataloader, NSDFScanDataset)
    assert ctx.rt_settings is not None
    assert ctx.rt_settings.n_samples_to_issue == 3 * (4 + 2)
    assert ctx.total_samples == 3 * (4 + 2)
    (eval_config,) = ctx.eval_configs
    assert eval_config.scorer.SCORER_ID == "nsdf_reconstruction"

    strategy = _build_nsdf_strategy(ctx)
    assert isinstance(strategy, NSDFScanStrategy)
    assert strategy.concurrency == 2
    assert strategy.dataset is ctx.dataloader


class _Strategy:
    """Records what execute.py hands a session-bound strategy."""

    def __init__(self, fail: bool = False) -> None:
        self.fail = fail
        self.results: list[QueryResult] = []
        self.bound: tuple[Any, Any] | None = None

    def on_sample_complete(self, result: QueryResult) -> None:
        self.results.append(result)
        if self.fail:
            raise RuntimeError("strategy bug")

    def bind_session(self, on_sample_complete: Any, publisher: Any) -> None:
        self.bound = (on_sample_complete, publisher)


@pytest.mark.unit
@pytest.mark.parametrize("fail", [False, True])
def test_wire_on_sample_complete_binds_and_routes(fail):
    collector = ResponseCollector()
    strategy = _Strategy(fail=fail)
    publisher = object()
    callback = _wire_on_sample_complete(collector, strategy, publisher)  # type: ignore[arg-type]
    assert strategy.bound == (callback, publisher)
    result = QueryResult(id="q", error=ErrorData(error_type="E", error_message="m"))
    callback(result)
    # The collector still sees the result when the strategy raises.
    assert strategy.results == [result]
    assert collector.count == 1


@pytest.mark.unit
def test_wire_without_strategy_is_the_collector_hook():
    collector = ResponseCollector()
    callback = _wire_on_sample_complete(collector, None, object())  # type: ignore[arg-type]
    assert callback == collector.on_complete_hook


class _BrokenWriter(_Strategy):
    def write_records(self, report_dir: Path) -> None:
        raise OSError("disk full")


@pytest.mark.unit
def test_write_strategy_records_never_raises(tmp_path):
    _write_strategy_records(None, tmp_path)
    _write_strategy_records(_Strategy(), tmp_path)  # type: ignore[arg-type]
    _write_strategy_records(_BrokenWriter(), tmp_path)  # type: ignore[arg-type]
    assert list(tmp_path.iterdir()) == []


@pytest.mark.unit
def test_write_strategy_records_skips_unexecuted_nsdf_strategy(monkeypatch, tmp_path):
    strategy = NSDFScanStrategy(loaded_dataset(monkeypatch, tmp_path), 1)
    report = tmp_path / "report"
    _write_strategy_records(strategy, report)
    assert not report.exists()
