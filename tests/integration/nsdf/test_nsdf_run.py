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

"""End-to-end NSDF closed-loop runs through ``run_benchmark``.

A small fake NSDF server (``EchoServer`` with a ``POST /v1/scan`` route)
answers open/step/close with a trivial model. The map is a tiny synthetic
``.npz`` registered through a patched manifest lookup (the dataset is loaded in
the main process, so the patch applies).
"""

import asyncio
import json
from pathlib import Path
from typing import Any

import pytest
import yaml
from aiohttp import web
from inference_endpoint.commands.benchmark.execute import run_benchmark
from inference_endpoint.commands.benchmark.pipeline import MetricsPipeline
from inference_endpoint.config.schema import BenchmarkConfig, TestMode
from inference_endpoint.exceptions import ExecutionError
from inference_endpoint.load_generator.session import BenchmarkSession
from inference_endpoint.testing.echo_server import EchoServer

from tests.nsdf_helpers import MAP_NAME, FakeNSDFModel, install_map

_CHAR = Path(__file__).resolve().parents[2] / "assets/tokenizers/char_chat"
_SEEDS = [17, 42, 73, 101]
_BUDGET = 5


class FakeNSDFServer(EchoServer):
    """Serves ``POST /v1/scan`` from ``FakeNSDFModel``.

    ``stall`` names ``(seed, op, step)`` requests that are answered only after
    ``stall_s`` seconds.
    """

    def __init__(self, stall: set[tuple[int, str, int]] | None = None) -> None:
        super().__init__(port=0)
        self.model = FakeNSDFModel()
        self.stall = stall or set()
        self.stall_s = 3.0
        self._seed_of: dict[str, int] = {}

    def _register_routes(self, app: web.Application) -> None:
        app.router.add_post("/v1/scan", self._handle_scan)

    async def _handle_scan(self, request: web.Request) -> web.Response:
        body = await request.json()
        answer = self.model.answer(body)
        if body["op"] == "open":
            self._seed_of[answer["session_id"]] = body["seed"]
        key = (
            self._seed_of.get(body.get("session_id", ""), body.get("seed", -1)),
            body["op"],
            body.get("step", 0),
        )
        if key in self.stall:
            await asyncio.sleep(self.stall_s)
        return web.json_response(answer)


@pytest.fixture
def nsdf_server_factory():
    servers: list[FakeNSDFServer] = []

    def factory(**kwargs: Any) -> FakeNSDFServer:
        server = FakeNSDFServer(**kwargs)
        server.start()
        servers.append(server)
        return server

    yield factory
    for server in servers:
        server.stop()


def _config(
    url: str, map_path: Path, report_dir: Path, step_timeout_s: float = 30.0
) -> BenchmarkConfig:
    raw = {
        "type": "online",
        "model_params": {"name": str(_CHAR)},
        "endpoint_config": {"endpoints": [url], "api_type": "nsdf_scan"},
        "datasets": [
            {
                "name": MAP_NAME,
                "path": str(map_path),
                "nsdf": {
                    "method": "ivr",
                    "seeds": _SEEDS,
                    "budget": _BUDGET,
                    "initial_points": 2,
                    "step_timeout_s": step_timeout_s,
                },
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
            "token_count_source": "client",
        },
        "report_dir": str(report_dir),
    }
    path = report_dir.parent / "nsdf.yaml"
    path.write_text(yaml.safe_dump(raw))
    # The same loader `benchmark from-config` uses.
    return BenchmarkConfig.from_yaml_file(path)


def _nsdf(report_dir: Path, name: str) -> Any:
    return json.loads((report_dir / "nsdf" / name).read_text())


def _scan_summary(report_dir: Path, seed: int) -> dict[str, Any]:
    path = report_dir / "nsdf" / "scans" / MAP_NAME / "ivr" / f"seed{seed}-repeat0"
    return json.loads((path / "summary.json").read_text())


@pytest.mark.integration
def test_full_run_completes_every_scan(nsdf_server_factory, monkeypatch, tmp_path):
    server = nsdf_server_factory()
    map_path = install_map(monkeypatch, tmp_path / "map.npz")
    report_dir = tmp_path / "report"
    run_benchmark(_config(server.url, map_path, report_dir), TestMode.PERF)

    summary = _nsdf(report_dir, "result_summary.json")
    assert summary["planned_runs"] == len(_SEEDS)
    assert summary["acquisition_completed_runs"] == len(_SEEDS)
    assert summary["failed_runs"] == 0
    assert summary["concurrency"] == 2
    assert [r["status"] for r in summary["runs"]] == ["completed"] * len(_SEEDS)
    assert [r["seed"] for r in summary["runs"]] == _SEEDS
    assert all(r["exposures"] == _BUDGET for r in summary["runs"])
    assert summary["by_scan_policy"][0]["completed_runs"] == len(_SEEDS)
    accuracy = _nsdf(report_dir, "accuracy_results.json")
    assert accuracy["complete"] is True
    assert accuracy["mean_final_nrmse"] is not None
    assert _nsdf(report_dir, "endpoint_system.json") == {"name": "fake-nsdf"}

    # Every scan sent open + budget steps + close; every session was closed.
    ops = server.model.ops
    assert ops.count("open") == ops.count("close") == len(_SEEDS)
    assert ops.count("step") == len(_SEEDS) * _BUDGET
    assert server.model.open_sessions == 0

    perf = json.loads((report_dir / "performance" / "result_summary.json").read_text())
    assert perf["complete"] is True
    assert perf["n_samples_issued"] == len(_SEEDS) * (_BUDGET + 2)
    assert perf["n_samples_failed"] == 0
    scores = json.loads((report_dir / "accuracy" / "accuracy_results.json").read_text())
    (entry,) = scores["accuracy_scores"]
    assert entry["score"] == pytest.approx(accuracy["mean_final_nrmse"])
    assert entry["complete"] is True


@pytest.mark.integration
def test_stalled_step_times_out_only_that_scan(
    nsdf_server_factory, monkeypatch, tmp_path
):
    server = nsdf_server_factory(stall={(42, "step", 2)})
    map_path = install_map(monkeypatch, tmp_path / "map.npz")
    report_dir = tmp_path / "report"
    config = _config(server.url, map_path, report_dir, step_timeout_s=0.5)
    # A failed scan is a scan result, not a run failure.
    run_benchmark(config, TestMode.PERF)

    stalled = _scan_summary(report_dir, 42)
    assert stalled["status"] == "failed"
    assert stalled["error_kind"] == "timeout"
    assert stalled["exposures"] == 1
    performance = _nsdf(report_dir, "performance.json")
    assert performance["failed_runs"] == 1
    assert performance["acquisition_completed_runs"] == len(_SEEDS) - 1
    # The stalled scan was closed exactly once.
    assert server.model.ops.count("close") == len(_SEEDS)
    accuracy = _nsdf(report_dir, "accuracy_results.json")
    assert accuracy["complete"] is False
    assert accuracy["completed_runs"] == len(_SEEDS) - 1
    perf = json.loads((report_dir / "performance" / "result_summary.json").read_text())
    # The timed-out step is counted once, as a failed sample.
    assert perf["n_samples_failed"] == 1


@pytest.mark.integration
def test_session_error_still_writes_records(nsdf_server_factory, monkeypatch, tmp_path):
    server = nsdf_server_factory()
    map_path = install_map(monkeypatch, tmp_path / "map.npz")
    report_dir = tmp_path / "report"
    original = BenchmarkSession.run

    async def failing_run(self, *args, **kwargs):
        await original(self, *args, **kwargs)
        raise RuntimeError("session broke")

    monkeypatch.setattr(BenchmarkSession, "run", failing_run)
    with pytest.raises(ExecutionError, match="session broke"):
        run_benchmark(_config(server.url, map_path, report_dir), TestMode.PERF)

    performance = _nsdf(report_dir, "performance.json")
    assert performance["acquisition_completed_runs"] == len(_SEEDS)
    assert len(performance["scan_dirs"]) == len(_SEEDS)
    assert _scan_summary(report_dir, 17)["status"] == "acquired"
    # Aborted runs are not scored.
    assert not (report_dir / "nsdf" / "result_summary.json").exists()


@pytest.mark.integration
def test_drain_error_on_clean_run_still_writes_records(
    nsdf_server_factory, monkeypatch, tmp_path
):
    server = nsdf_server_factory()
    map_path = install_map(monkeypatch, tmp_path / "map.npz")
    report_dir = tmp_path / "report"
    original = MetricsPipeline.drain_and_build_report

    async def failing_drain(self, *args, **kwargs):
        await original(self, *args, **kwargs)
        raise RuntimeError("drain broke")

    monkeypatch.setattr(MetricsPipeline, "drain_and_build_report", failing_drain)
    with pytest.raises(RuntimeError, match="drain broke"):
        run_benchmark(_config(server.url, map_path, report_dir), TestMode.PERF)

    performance = _nsdf(report_dir, "performance.json")
    assert performance["acquisition_completed_runs"] == len(_SEEDS)
    for seed in _SEEDS:
        assert _scan_summary(report_dir, seed)["status"] == "acquired"
