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

"""NSDFScanStrategy driven by a fake phase issuer that answers like a server.

``ScanIssuer`` plays the session: it records every request, answers it one
event-loop turn later through the real ``NSDFScanAdapter.decode_response`` and
routes the result to the callback bound with ``bind_session``, dropping answers
to requests already marked done (as ``BenchmarkSession`` does).
"""

import asyncio
import json
from collections.abc import Callable
from pathlib import Path
from typing import Any

import numpy as np
import pytest
from inference_endpoint.core.record import ErrorEventType, EventRecord, SampleEventType
from inference_endpoint.core.types import ErrorData, QueryResult
from inference_endpoint.evaluation.nsdf_scorer import NSDFReconstructionScorer
from inference_endpoint.load_generator.strategy import RecordsWriter
from inference_endpoint.nsdf.adapter import NSDFScanAdapter
from inference_endpoint.nsdf.strategy import NSDFScanStrategy

from tests.nsdf_helpers import MAP_NAME, N_POINTS, FakeNSDFModel, loaded_dataset

STALL = object()
# Hook: (scan_index, request, answer) -> answer dict, QueryResult, or STALL.
Mutator = Callable[[int, dict[str, Any], dict[str, Any]], Any]


class _Publisher:
    def __init__(self) -> None:
        self.records: list[EventRecord] = []

    def publish(self, record: EventRecord) -> None:
        self.records.append(record)


class ScanIssuer:
    def __init__(
        self,
        strategy: NSDFScanStrategy,
        mutate: Mutator | None = None,
        stop_after: int | None = None,
        auto: bool = True,
    ) -> None:
        self.strategy = strategy
        self.model = FakeNSDFModel()
        self.mutate = mutate
        self.stop_after = stop_after
        self.auto = auto
        self.issued_count = 0
        self.issue_calls = 0
        self.requests: list[tuple[str, int, dict[str, Any]]] = []
        self.pending: dict[str, tuple[int, dict[str, Any]]] = {}
        self.stalled: dict[str, tuple[int, dict[str, Any]]] = {}
        self.uuid_to_index: dict[str, int] = {}
        self.uuid_to_conv_info: dict[str, tuple[str, int | None]] = {}
        self.completed_uuids: set[str] = set()
        self.inflight = 0
        self.violations: list[str] = []
        self.max_running = 0
        self.max_inflight_scans = 0
        self.results: list[QueryResult] = []
        self.publisher = _Publisher()
        strategy.bind_session(self.on_complete, self.publisher)

    # -- PhaseIssuerProtocol --------------------------------------------------

    def issue(
        self,
        sample_index: int,
        data_override: dict | None = None,
        conversation_id: str = "",
        turn: int | None = None,
    ) -> str | None:
        self.issue_calls += 1
        if self.stop_after is not None and self.issued_count >= self.stop_after:
            return None
        assert data_override is not None
        request = data_override["request"]
        if sample_index in self._inflight_scans():
            self.violations.append(f"scan {sample_index}: two requests in flight")
        query_id = f"q{self.issued_count:04d}"
        self.issued_count += 1
        self.inflight += 1
        self.requests.append((query_id, sample_index, request))
        self.pending[query_id] = (sample_index, request)
        self.uuid_to_index[query_id] = sample_index
        self.uuid_to_conv_info[query_id] = (conversation_id, turn)
        self.max_running = max(self.max_running, self.strategy._running)
        self.max_inflight_scans = max(
            self.max_inflight_scans, len(self._inflight_scans())
        )
        if self.auto:
            asyncio.get_running_loop().call_soon(self.deliver, query_id)
        return query_id

    def register_skipped(
        self,
        sample_index: int,
        conversation_id: str = "",
        turn: int | None = None,
    ) -> str | None:
        raise AssertionError("NSDF scans never register skipped samples")

    def mark_inflight_complete(self) -> None:
        self.inflight -= 1

    def stop_performance_tracking(self) -> None:
        pass  # The NSDF strategy never stops tracking early.

    # -- server side ------------------------------------------------------------

    def _inflight_scans(self) -> set[int]:
        return {
            idx
            for qid, (idx, _) in {**self.pending, **self.stalled}.items()
            if qid not in self.completed_uuids
        }

    def deliver(self, query_id: str) -> None:
        if query_id not in self.pending:
            return
        sample_index, request = self.pending[query_id]
        answer: Any = self.model.answer(request)
        if self.mutate is not None:
            answer = self.mutate(sample_index, request, answer)
        if answer is STALL:
            self.stalled[query_id] = self.pending.pop(query_id)
            return
        del self.pending[query_id]
        if isinstance(answer, QueryResult):
            result = answer
        else:
            result = NSDFScanAdapter.decode_response(
                json.dumps(answer).encode(), query_id
            )
        self.send(query_id, result)

    def send(self, query_id: str, result: QueryResult) -> None:
        if query_id in self.completed_uuids:
            return  # Late answer to a request already marked done.
        self.completed_uuids.add(query_id)
        self.inflight -= 1
        self.on_complete(result)

    def on_complete(self, result: QueryResult) -> None:
        self.results.append(result)
        self.strategy.on_sample_complete(result)

    # -- views ------------------------------------------------------------------

    def ops(self, scan: int) -> list[str]:
        return [r["op"] for _, idx, r in self.requests if idx == scan]

    def steps(self, scan: int) -> list[dict[str, Any]]:
        return [r for _, idx, r in self.requests if idx == scan and r["op"] == "step"]


def _error(query_id: str, message: str = "HTTP 500: boom") -> QueryResult:
    return QueryResult(
        id=query_id, error=ErrorData(error_type="HTTPError", error_message=message)
    )


async def _run(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
    concurrency: int = 2,
    mutate: Mutator | None = None,
    stop_after: int | None = None,
    **cfg: Any,
) -> tuple[NSDFScanStrategy, ScanIssuer]:
    dataset = loaded_dataset(monkeypatch, tmp_path, **cfg)
    strategy = NSDFScanStrategy(dataset, concurrency)
    issuer = ScanIssuer(strategy, mutate=mutate, stop_after=stop_after)
    count = await asyncio.wait_for(strategy.execute(issuer), timeout=10)
    assert count == issuer.issued_count
    assert issuer.violations == []
    return strategy, issuer


def _statuses(strategy: NSDFScanStrategy) -> list[str]:
    return [s.status for s in strategy.scans]


# -- normal runs -----------------------------------------------------------------


@pytest.mark.unit
@pytest.mark.asyncio
async def test_all_scans_acquire(monkeypatch, tmp_path):
    strategy, issuer = await _run(monkeypatch, tmp_path)
    assert _statuses(strategy) == ["acquired"] * 3
    for scan in range(3):
        assert issuer.ops(scan) == ["open"] + ["step"] * 5 + ["close"]
    assert issuer.issued_count == 3 * 7
    assert issuer.inflight == 0
    assert issuer.model.open_sessions == 0
    assert strategy.first_issue_ns is not None
    assert strategy.last_answer_ns is not None
    assert strategy.last_answer_ns >= strategy.first_issue_ns


@pytest.mark.unit
@pytest.mark.asyncio
async def test_open_request_carries_positions_method_and_seed(monkeypatch, tmp_path):
    strategy, issuer = await _run(monkeypatch, tmp_path)
    opens = [r for _, _, r in issuer.requests if r["op"] == "open"]
    assert [r["seed"] for r in opens] == [17, 42, 73]
    assert opens[0]["coordinates"] == strategy.dataset.coordinates.tolist()
    assert opens[0]["method"] == {"policy": "ivr", "length_scale": 0.2, "alpha": 0.1}
    assert all("values" not in r and "y" not in r for r in opens)


@pytest.mark.unit
@pytest.mark.asyncio
async def test_startup_points_follow_the_seed(monkeypatch, tmp_path):
    strategy, issuer = await _run(monkeypatch, tmp_path, initial_points=3)
    for scan in strategy.scans:
        expected = np.random.default_rng(scan.seed).choice(N_POINTS, 3, replace=False)
        assert scan.startup == expected.tolist()
        ids = [r["candidate_id"] for r in issuer.steps(scan.index)]
        assert ids[:3] == expected.tolist()


@pytest.mark.unit
@pytest.mark.asyncio
async def test_select_next_rule_and_values(monkeypatch, tmp_path):
    strategy, issuer = await _run(monkeypatch, tmp_path, initial_points=2, budget=5)
    values = strategy.dataset.values
    for scan in strategy.scans:
        steps = issuer.steps(scan.index)
        assert [r["step"] for r in steps] == [1, 2, 3, 4, 5]
        assert [r["select_next"] for r in steps] == [False, True, True, True, False]
        for r in steps:
            assert r["value"] == float(values[r["candidate_id"]])
            assert r["session_id"] == scan.session_id
        # After the startup points the fake server picks the lowest unused id.
        ids = [r["candidate_id"] for r in steps]
        assert len(set(ids)) == 5
        for i in range(2, 5):
            used = set(ids[:i])
            assert ids[i] == min(set(range(N_POINTS)) - used)


@pytest.mark.unit
@pytest.mark.asyncio
async def test_budget_equal_to_initial_points_never_selects(monkeypatch, tmp_path):
    _, issuer = await _run(monkeypatch, tmp_path, initial_points=3, budget=3)
    assert all(not r["select_next"] for _, _, r in issuer.requests if r["op"] == "step")


@pytest.mark.unit
@pytest.mark.asyncio
@pytest.mark.parametrize("concurrency", [1, 2, 5])
async def test_concurrency_limit(monkeypatch, tmp_path, concurrency):
    strategy, issuer = await _run(
        monkeypatch, tmp_path, concurrency=concurrency, seeds=(1, 2, 3, 4)
    )
    assert issuer.max_running == min(concurrency, 4)
    assert issuer.max_inflight_scans == min(concurrency, 4)
    assert _statuses(strategy) == ["acquired"] * 4


@pytest.mark.unit
@pytest.mark.asyncio
async def test_concurrency_one_runs_scans_in_order(monkeypatch, tmp_path):
    _, issuer = await _run(monkeypatch, tmp_path, concurrency=1)
    order = [idx for _, idx, _ in issuer.requests]
    assert order == sorted(order)


@pytest.mark.unit
@pytest.mark.asyncio
async def test_issue_carries_scan_conversation_and_turn(monkeypatch, tmp_path):
    _, issuer = await _run(monkeypatch, tmp_path)
    for qid, idx, _ in issuer.requests:
        conv, turn = issuer.uuid_to_conv_info[qid]
        assert conv == f"scan{idx}"
    turns = [
        issuer.uuid_to_conv_info[q][1] for q, idx, _ in issuer.requests if idx == 0
    ]
    assert turns == list(range(7))


@pytest.mark.unit
@pytest.mark.asyncio
async def test_records_roundtrip_and_server_timings(monkeypatch, tmp_path):
    strategy, _ = await _run(monkeypatch, tmp_path)
    scan = strategy.scans[0]
    assert scan.initialize_s == 0.001
    assert scan.initialize_roundtrip_s >= 0
    assert scan.server == {"name": "fake-nsdf"}
    assert len(scan.steps) == 5
    for _, _, roundtrip, tell, predict, ask in scan.steps:
        assert roundtrip >= 0
        assert (tell, predict, ask) == (0.0001, 0.0002, 0.0003)
    assert scan.forecasts.shape == (5, N_POINTS)


# -- bad answers -------------------------------------------------------------------


def _on_step(at: int, scan: int = 0, **changes: Any) -> Mutator:
    """Change the answer to step ``at`` of ``scan``."""

    def mutate(idx: int, request: dict[str, Any], answer: dict[str, Any]) -> Any:
        if idx == scan and request["op"] == "step" and request["step"] == at:
            return {**answer, **changes}
        return answer

    return mutate


_BAD = [
    (_on_step(2, step=3), "out-of-order"),
    (_on_step(2, tell_s=-1.0), "invalid timing"),
    (_on_step(1, forecast=[0.0] * (N_POINTS - 1)), "wrong length"),
    (_on_step(1, stddev=[1.0] * (N_POINTS + 1)), "wrong length"),
    (_on_step(3, next_candidate_id=N_POINTS), "Invalid or repeated candidate"),
    (_on_step(3, next_candidate_id=-1), "Invalid or repeated candidate"),
]


@pytest.mark.unit
@pytest.mark.asyncio
@pytest.mark.parametrize(
    "mutate, message",
    _BAD,
    ids=[
        "out-of-order",
        "negative-time",
        "short-forecast",
        "long-stddev",
        "next-out-of-range",
        "next-negative",
    ],
)
async def test_bad_answer_fails_scan_and_closes_once(
    monkeypatch, tmp_path, mutate, message
):
    strategy, issuer = await _run(monkeypatch, tmp_path, mutate=mutate)
    scan = strategy.scans[0]
    assert scan.status == "failed"
    assert scan.error_kind == "bad answer"
    assert message in (scan.error or "")
    assert issuer.ops(0).count("close") == 1
    assert issuer.ops(0)[-1] == "close"
    assert _statuses(strategy)[1:] == ["acquired", "acquired"]
    assert issuer.model.open_sessions == 0


@pytest.mark.unit
@pytest.mark.asyncio
async def test_repeated_next_candidate_is_a_bad_answer(monkeypatch, tmp_path):
    def mutate(idx: int, request: dict[str, Any], answer: dict[str, Any]) -> Any:
        if idx == 0 and request["op"] == "step" and request["step"] == 3:
            return {**answer, "next_candidate_id": request["candidate_id"]}
        return answer

    strategy, issuer = await _run(monkeypatch, tmp_path, mutate=mutate)
    assert strategy.scans[0].error_kind == "bad answer"
    assert "repeated" in (strategy.scans[0].error or "")
    assert len(issuer.steps(0)) == 3
    assert issuer.ops(0).count("close") == 1
    # As in the NSDF runner, the step whose next point is bad is not recorded.
    assert len(strategy.scans[0].steps) == 2


@pytest.mark.unit
@pytest.mark.asyncio
async def test_missing_next_candidate_when_needed_is_a_bad_answer(
    monkeypatch, tmp_path
):
    strategy, issuer = await _run(
        monkeypatch, tmp_path, mutate=_on_step(2, next_candidate_id=None)
    )
    assert strategy.scans[0].error_kind == "bad answer"
    assert issuer.ops(0).count("close") == 1


@pytest.mark.unit
@pytest.mark.asyncio
async def test_answer_of_the_wrong_op_is_a_bad_answer(monkeypatch, tmp_path):
    def mutate(idx: int, request: dict[str, Any], answer: dict[str, Any]) -> Any:
        if idx == 1 and request["op"] == "step" and request["step"] == 1:
            return {"op": "close", "closed": True}
        return answer

    strategy, issuer = await _run(monkeypatch, tmp_path, mutate=mutate)
    assert strategy.scans[1].error_kind == "bad answer"
    assert strategy.scans[1].error == "expected a step answer"
    assert issuer.ops(1) == ["open", "step", "close"]


@pytest.mark.unit
@pytest.mark.asyncio
async def test_error_result_is_an_error_answer(monkeypatch, tmp_path):
    issued: dict[tuple[int, int], str] = {}

    def mutate(idx: int, request: dict[str, Any], answer: dict[str, Any]) -> Any:
        if idx == 2 and request["op"] == "step" and request["step"] == 4:
            return _error(issued[(idx, 4)])
        return answer

    dataset = loaded_dataset(monkeypatch, tmp_path)
    strategy = NSDFScanStrategy(dataset, 2)
    issuer = ScanIssuer(strategy, mutate=mutate)
    original_issue = issuer.issue

    def issue(sample_index, data_override=None, conversation_id="", turn=None):
        qid = original_issue(sample_index, data_override, conversation_id, turn)
        request = data_override["request"] if data_override else {}
        if qid is not None and request.get("op") == "step":
            issued[(sample_index, request["step"])] = qid
        return qid

    issuer.issue = issue  # type: ignore[method-assign]
    await asyncio.wait_for(strategy.execute(issuer), timeout=10)
    scan = strategy.scans[2]
    assert scan.status == "failed"
    assert scan.error_kind == "error answer"
    assert "boom" in (scan.error or "")
    assert len(scan.steps) == 3
    assert issuer.ops(2).count("close") == 1


@pytest.mark.unit
@pytest.mark.asyncio
async def test_failed_open_sends_no_close(monkeypatch, tmp_path):
    def mutate(idx: int, request: dict[str, Any], answer: dict[str, Any]) -> Any:
        if idx == 0 and request["op"] == "open":
            return _error(next(q for q, i, _ in issuer_ref[0].requests if i == 0))
        return answer

    issuer_ref: list[ScanIssuer] = []
    dataset = loaded_dataset(monkeypatch, tmp_path)
    strategy = NSDFScanStrategy(dataset, 2)
    issuer = ScanIssuer(strategy, mutate=mutate)
    issuer_ref.append(issuer)
    await asyncio.wait_for(strategy.execute(issuer), timeout=10)
    assert strategy.scans[0].status == "failed"
    assert strategy.scans[0].error_kind == "error answer"
    assert issuer.ops(0) == ["open"]
    assert _statuses(strategy)[1:] == ["acquired", "acquired"]


@pytest.mark.unit
@pytest.mark.asyncio
async def test_failed_close_still_ends_scan(monkeypatch, tmp_path):
    issuer_ref: list[ScanIssuer] = []

    def mutate(idx: int, request: dict[str, Any], answer: dict[str, Any]) -> Any:
        if idx == 0 and request["op"] == "close":
            qid = [q for q, i, r in issuer_ref[0].requests if i == 0][-1]
            return _error(qid)
        return answer

    dataset = loaded_dataset(monkeypatch, tmp_path)
    strategy = NSDFScanStrategy(dataset, 2)
    issuer = ScanIssuer(strategy, mutate=mutate)
    issuer_ref.append(issuer)
    await asyncio.wait_for(strategy.execute(issuer), timeout=10)
    # The measurements are complete; a failed close does not undo them.
    assert _statuses(strategy) == ["acquired"] * 3
    assert issuer.ops(0).count("close") == 1


# -- timeouts ------------------------------------------------------------------


@pytest.mark.unit
@pytest.mark.asyncio
async def test_timeout_fails_scan_once_and_closes_once(monkeypatch, tmp_path):
    def mutate(idx: int, request: dict[str, Any], answer: dict[str, Any]) -> Any:
        if idx == 1 and request["op"] == "step" and request["step"] == 2:
            return STALL
        return answer

    strategy, issuer = await _run(
        monkeypatch, tmp_path, mutate=mutate, step_timeout_s=0.05
    )
    scan = strategy.scans[1]
    assert scan.status == "failed"
    assert scan.error_kind == "timeout"
    assert "step request timed out" in (scan.error or "")
    assert issuer.ops(1) == ["open", "step", "step", "close"]
    assert _statuses(strategy) == ["acquired", "failed", "acquired"]
    assert sum(s.error_kind == "timeout" for s in strategy.scans) == 1

    # One synthetic failure reached the session callback (and was ignored by
    # the strategy), with ERROR then COMPLETE on the event publisher.
    (stalled_qid,) = issuer.stalled
    synthetic = [r for r in issuer.results if r.error is not None]
    assert [r.id for r in synthetic] == [stalled_qid]
    assert synthetic[0].error.error_type == "NSDFRequestTimeout"
    assert [(r.event_type, r.sample_uuid) for r in issuer.publisher.records] == [
        (ErrorEventType.GENERIC, stalled_qid),
        (SampleEventType.COMPLETE, stalled_qid),
    ]
    assert issuer.publisher.records[0].conversation_id == "scan1"
    assert stalled_qid in issuer.completed_uuids
    assert issuer.inflight == 0

    # A late answer to the timed-out request changes nothing.
    strategy.on_sample_complete(
        NSDFScanAdapter.decode_response(
            json.dumps({"op": "close", "closed": True}).encode(), stalled_qid
        )
    )
    assert scan.status == "failed"
    assert issuer.ops(1).count("close") == 1


@pytest.mark.unit
@pytest.mark.asyncio
async def test_open_timeout_sends_no_close(monkeypatch, tmp_path):
    def mutate(idx: int, request: dict[str, Any], answer: dict[str, Any]) -> Any:
        return STALL if idx == 0 and request["op"] == "open" else answer

    strategy, issuer = await _run(
        monkeypatch, tmp_path, mutate=mutate, step_timeout_s=0.05
    )
    assert strategy.scans[0].error_kind == "timeout"
    assert issuer.ops(0) == ["open"]


@pytest.mark.unit
@pytest.mark.asyncio
async def test_close_timeout_ends_scan_without_second_close(monkeypatch, tmp_path):
    def mutate(idx: int, request: dict[str, Any], answer: dict[str, Any]) -> Any:
        return STALL if idx == 0 and request["op"] == "close" else answer

    strategy, issuer = await _run(
        monkeypatch, tmp_path, mutate=mutate, step_timeout_s=0.05
    )
    assert strategy.scans[0].status == "acquired"
    assert issuer.ops(0).count("close") == 1
    assert len(issuer.publisher.records) == 2


@pytest.mark.unit
@pytest.mark.asyncio
async def test_timeout_after_a_bad_answer_closes_only_once(monkeypatch, tmp_path):
    def mutate(idx: int, request: dict[str, Any], answer: dict[str, Any]) -> Any:
        if idx == 0 and request["op"] == "step" and request["step"] == 1:
            return {**answer, "step": 9}
        if idx == 0 and request["op"] == "close":
            return STALL
        return answer

    strategy, issuer = await _run(
        monkeypatch, tmp_path, mutate=mutate, step_timeout_s=0.05
    )
    scan = strategy.scans[0]
    assert scan.error_kind == "bad answer"
    assert issuer.ops(0) == ["open", "step", "close"]


# -- stopping ------------------------------------------------------------------


@pytest.mark.unit
@pytest.mark.asyncio
async def test_issue_returning_none_interrupts_and_ends_run(monkeypatch, tmp_path):
    strategy, issuer = await _run(monkeypatch, tmp_path, stop_after=4)
    assert issuer.issued_count == 4
    # One refused call per running scan, then nothing more.
    assert issuer.issue_calls == 4 + 2
    assert _statuses(strategy) == ["interrupted"] * 3
    assert strategy.scans[2].error == "not started: run stopped"
    assert "run stopped before the" in (strategy.scans[0].error or "")
    assert strategy.scans[2].requests == 0


@pytest.mark.unit
@pytest.mark.asyncio
async def test_issue_returning_none_on_first_open(monkeypatch, tmp_path):
    strategy, issuer = await _run(monkeypatch, tmp_path, stop_after=0)
    assert issuer.issue_calls == 1
    assert _statuses(strategy) == ["interrupted"] * 3


@pytest.mark.unit
@pytest.mark.asyncio
async def test_done_waits_for_inflight_requests(monkeypatch, tmp_path):
    dataset = loaded_dataset(monkeypatch, tmp_path)
    strategy = NSDFScanStrategy(dataset, 2)
    issuer = ScanIssuer(strategy, auto=False)
    task = asyncio.create_task(strategy.execute(issuer))
    await asyncio.sleep(0)
    assert sorted(issuer.pending) == ["q0000", "q0001"]
    issuer.deliver("q0000")  # scan 0 opens and sends step 1 (q0002)
    issuer.stop_after = issuer.issued_count  # the session stops issuing
    issuer.deliver("q0001")  # scan 1 opens; its step is refused
    await asyncio.sleep(0.01)
    assert strategy.scans[1].status == "interrupted"
    assert not task.done(), "execute() returned with a request in flight"
    issuer.deliver("q0002")  # scan 0's step answer; its next step is refused
    await asyncio.wait_for(task, timeout=5)
    assert _statuses(strategy) == ["interrupted"] * 3
    assert issuer.pending == {}


@pytest.mark.unit
@pytest.mark.asyncio
async def test_empty_scan_list_returns_at_once(monkeypatch, tmp_path):
    dataset = loaded_dataset(monkeypatch, tmp_path)
    dataset.data = []
    strategy = NSDFScanStrategy(dataset, 2)
    issuer = ScanIssuer(strategy)
    assert await asyncio.wait_for(strategy.execute(issuer), timeout=5) == 0


# -- internal errors ---------------------------------------------------------------


@pytest.mark.unit
@pytest.mark.asyncio
async def test_handler_exception_fails_only_that_scan(monkeypatch, tmp_path):
    dataset = loaded_dataset(monkeypatch, tmp_path)
    strategy = NSDFScanStrategy(dataset, 2)
    original = strategy._on_step

    def on_step(scan, answer, roundtrip_s):
        if scan.index == 1 and len(scan.steps) == 2:
            raise RuntimeError("strategy bug")
        original(scan, answer, roundtrip_s)

    monkeypatch.setattr(strategy, "_on_step", on_step)
    issuer = ScanIssuer(strategy)
    await asyncio.wait_for(strategy.execute(issuer), timeout=10)
    scan = strategy.scans[1]
    assert scan.status == "failed"
    assert scan.error_kind == "internal"
    assert scan.error == "RuntimeError: strategy bug"
    assert issuer.ops(1).count("close") == 1
    assert _statuses(strategy) == ["acquired", "failed", "acquired"]
    assert issuer.violations == []


@pytest.mark.unit
@pytest.mark.asyncio
async def test_unrecoverable_internal_error_stops_run_and_raises(monkeypatch, tmp_path):
    dataset = loaded_dataset(monkeypatch, tmp_path)
    strategy = NSDFScanStrategy(dataset, 1)

    def broken(*args, **kwargs):
        raise RuntimeError("strategy bug")

    monkeypatch.setattr(strategy, "_on_open", broken)
    monkeypatch.setattr(strategy, "_fail", broken)
    issuer = ScanIssuer(strategy)
    with pytest.raises(RuntimeError, match="strategy bug"):
        await asyncio.wait_for(strategy.execute(issuer), timeout=5)
    assert strategy.scans[1].status == "interrupted"


@pytest.mark.unit
@pytest.mark.asyncio
async def test_unknown_result_is_ignored(monkeypatch, tmp_path):
    strategy, _ = await _run(monkeypatch, tmp_path)
    strategy.on_sample_complete(_error("not-ours"))
    assert _statuses(strategy) == ["acquired"] * 3


@pytest.mark.unit
def test_strategy_needs_a_loaded_dataset(monkeypatch, tmp_path):
    dataset = loaded_dataset(monkeypatch, tmp_path)
    dataset.values = None
    with pytest.raises(ValueError, match="loaded"):
        NSDFScanStrategy(dataset, 1)


# -- records -------------------------------------------------------------------


@pytest.mark.unit
def test_strategy_is_a_records_writer(monkeypatch, tmp_path):
    strategy = NSDFScanStrategy(loaded_dataset(monkeypatch, tmp_path), 1)
    assert isinstance(strategy, RecordsWriter)


@pytest.mark.unit
def test_write_records_does_nothing_before_execute(monkeypatch, tmp_path):
    strategy = NSDFScanStrategy(loaded_dataset(monkeypatch, tmp_path), 1)
    report = tmp_path / "report"
    strategy.write_records(report)
    assert not report.exists()


def _scan_dir(base: Path, seed: int) -> Path:
    return base / "nsdf" / "scans" / MAP_NAME / "ivr" / f"seed{seed}-repeat0"


@pytest.mark.unit
@pytest.mark.asyncio
async def test_write_records_output(monkeypatch, tmp_path):
    strategy, _ = await _run(
        monkeypatch,
        tmp_path,
        mutate=_on_step(2, scan=1, tell_s=-1.0),
        instrument_profile={
            "status": "scenario",
            "exposure_s": 2.0,
            "movement_s_per_cm": 10.0,
            "settling_s": 0.5,
        },
    )
    report = tmp_path / "report"
    strategy.write_records(report)
    base = report / "nsdf"

    performance = json.loads((base / "performance.json").read_text())
    assert performance["concurrency"] == 2
    assert performance["planned_runs"] == 3
    assert performance["acquisition_completed_runs"] == 2
    assert performance["failed_runs"] == 1
    assert performance["interrupted_runs"] == 0
    assert performance["elapsed_wall_s"] > 0
    assert performance["completed_scans_per_s"] == pytest.approx(
        2 / performance["elapsed_wall_s"]
    )
    assert set(performance["request_latency_s"]) == {"p50", "p90", "p95"}
    assert performance["instrument_profile"]["exposure_s"] == 2.0
    assert performance["instrument_profile"]["status"] == "scenario"
    assert performance["scan_dirs"] == [
        f"scans/{MAP_NAME}/ivr/seed{s}-repeat0" for s in (17, 42, 73)
    ]
    assert json.loads((base / "endpoint_system.json").read_text()) == {
        "name": "fake-nsdf"
    }

    ok = _scan_dir(report, 17)
    summary = json.loads((ok / "summary.json").read_text())
    assert summary["status"] == "acquired"
    assert summary["exposures"] == 5
    assert summary["dataset"] == MAP_NAME
    assert summary["policy"] == "ivr"
    assert summary["seed"] == 17 and summary["repeat"] == 0
    assert summary["budget"] == 5
    assert summary["data_content_sha256"] == strategy.dataset.record["content_sha256"]
    assert summary["initialize_s"] == 0.001
    for key in ("acquisition_wall_s", "wall_s", "algorithm_s", "client_overhead_s"):
        assert summary[key] >= 0

    events = [
        json.loads(line) for line in (ok / "events.jsonl").read_text().splitlines()
    ]
    assert [e["step"] for e in events] == [1, 2, 3, 4, 5]
    assert [e["initial"] for e in events] == [True, True, False, False, False]
    scan = strategy.scans[0]
    assert [e["candidate_id"] for e in events] == [s[0] for s in scan.steps]
    x = strategy.dataset.coordinates
    ids = [e["candidate_id"] for e in events]
    travel = np.cumsum(
        [0.0]
        + [np.linalg.norm(x[b] - x[a]) / 10 for a, b in zip(ids, ids[1:], strict=False)]
    )
    for i, event in enumerate(events):
        assert event["observed_value"] == float(strategy.dataset.values[ids[i]])
        assert event["travel_cm"] == pytest.approx(travel[i])
        assert event["exposure_s"] == pytest.approx(2.0 * (i + 1))
        assert event["settling_s"] == pytest.approx(0.5 * (i + 1))
        assert event["movement_s"] == pytest.approx(travel[i] * 10.0)
        assert event["instrument_s"] == pytest.approx(2.5 * (i + 1) + travel[i] * 10.0)
        assert event["algorithm_s"] == pytest.approx(0.001 + 0.0006 * (i + 1))
        assert event["serial_time_s"] == pytest.approx(
            event["instrument_s"] + event["algorithm_s"] + event["client_overhead_s"]
        )
        assert event["timing"] == {
            "tell_s": 0.0001,
            "predict_s": 0.0002,
            "ask_s": 0.0003,
        }
    assert summary["instrument_s"] == events[-1]["instrument_s"]
    with np.load(ok / "forecasts.npz") as arrays:
        assert arrays["mean"].shape == (5, N_POINTS)
        assert arrays["stddev"].shape == (5, N_POINTS)

    bad = _scan_dir(report, 42)
    failed = json.loads((bad / "summary.json").read_text())
    assert failed["status"] == "failed"
    assert failed["error_kind"] == "bad answer"
    assert failed["error"] == "Endpoint returned invalid timing"
    assert failed["exposures"] == 1
    assert not (bad / "forecasts.npz").exists()
    assert len((bad / "events.jsonl").read_text().splitlines()) == 1


@pytest.mark.unit
@pytest.mark.asyncio
async def test_write_records_after_interrupted_run(monkeypatch, tmp_path):
    strategy, _ = await _run(monkeypatch, tmp_path, stop_after=0)
    strategy.write_records(tmp_path / "report")
    performance = json.loads(
        (tmp_path / "report" / "nsdf" / "performance.json").read_text()
    )
    assert performance["interrupted_runs"] == 3
    assert performance["elapsed_wall_s"] == 0.0
    assert performance["request_latency_s"] == {}
    assert not (tmp_path / "report" / "nsdf" / "endpoint_system.json").exists()


# -- scorer on the records -------------------------------------------------------------


def _scorer(
    strategy: NSDFScanStrategy, report: Path, **extras: Any
) -> NSDFReconstructionScorer:
    # The base Scorer reads the run's sample index map; the NSDF scorer does
    # not use it, so an empty map for the performance phase is enough.
    (report / "sample_idx_map.json").write_text(json.dumps({"performance": {}}))
    return NSDFReconstructionScorer("performance", strategy.dataset, report, **extras)


@pytest.mark.unit
@pytest.mark.asyncio
async def test_scorer_on_completed_run(monkeypatch, tmp_path):
    strategy, _ = await _run(monkeypatch, tmp_path)
    report = tmp_path / "report"
    strategy.write_records(report)
    scorer = _scorer(strategy, report)
    score, repeats = scorer.score()
    assert repeats == 1
    assert scorer.complete is True
    base = report / "nsdf"
    accuracy = json.loads((base / "accuracy_results.json").read_text())
    summary = json.loads((base / "result_summary.json").read_text())
    assert accuracy["completed_runs"] == accuracy["expected_runs"] == 3
    finals = [r["final_nrmse"] for r in summary["runs"]]
    assert score == pytest.approx(np.mean(finals))
    assert all(r["status"] == "completed" for r in summary["runs"])
    assert summary["by_scan_policy"][0]["completed_runs"] == 3
    breakdown = scorer.score_breakdown()
    assert breakdown is not None and breakdown["completed_scans"] == 3
    events = (_scan_dir(report, 17) / "events.jsonl").read_text().splitlines()
    assert "nrmse" in json.loads(events[-1])


@pytest.mark.unit
@pytest.mark.asyncio
async def test_scorer_without_completed_scans_gives_none(monkeypatch, tmp_path):
    def mutate(idx: int, request: dict[str, Any], answer: dict[str, Any]) -> Any:
        return {**answer, "step": 0} if request["op"] == "step" else answer

    strategy, _ = await _run(monkeypatch, tmp_path, mutate=mutate)
    assert _statuses(strategy) == ["failed"] * 3
    report = tmp_path / "report"
    strategy.write_records(report)
    scorer = _scorer(strategy, report, max_nrmse=0.5)
    score, _ = scorer.score()
    assert score is None
    assert scorer.complete is False
    breakdown = scorer.score_breakdown()
    assert breakdown is not None
    assert breakdown["completed_scans"] == 0
    assert breakdown["quality_pass"] is False
    summary = json.loads((report / "nsdf" / "result_summary.json").read_text())
    assert summary["by_scan_policy"][0]["final_nrmse"] is None


@pytest.mark.unit
@pytest.mark.asyncio
async def test_cancel_with_requests_out_interrupts_every_scan(monkeypatch, tmp_path):
    def mutate(idx: int, request: dict[str, Any], answer: dict[str, Any]) -> Any:
        if request["op"] == "step" and request["step"] == 2:
            return STALL
        return answer

    dataset = loaded_dataset(monkeypatch, tmp_path)
    strategy = NSDFScanStrategy(dataset, 2)
    issuer = ScanIssuer(strategy, mutate=mutate)
    task = asyncio.create_task(strategy.execute(issuer))
    for _ in range(200):
        if len(issuer.stalled) == 2:
            break
        await asyncio.sleep(0.005)
    assert len(issuer.stalled) == 2
    task.cancel()  # As BenchmarkSession.stop() does on Ctrl-C or a run timeout.
    with pytest.raises(asyncio.CancelledError):
        await task
    assert _statuses(strategy) == ["interrupted"] * 3
    assert strategy.scans[0].error == "run stopped while waiting for the step answer"
    assert strategy.scans[2].error == "not started: run stopped"
    assert strategy.scans[0].ended and strategy.scans[1].ended

    report = tmp_path / "report"
    strategy.write_records(report)
    performance = json.loads((report / "nsdf" / "performance.json").read_text())
    assert performance["interrupted_runs"] == 3
    assert performance["planned_runs"] == 3
