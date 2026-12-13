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

"""Closed-loop load strategy for NSDF scans.

Runs ``target_concurrency`` scans at once. Each scan is a chain of requests to
one server session: ``open``, ``budget`` steps, ``close``. A step's point comes
from the seed (first ``initial_points`` steps) or from the server's previous
answer; its value is read from the client-side recorded map. One scan never has
two requests in flight.

Timing follows the NSDF runner (``runner.run_trial``): the round trip of a
request runs from just before ``issue()`` to the response's ``completed_at``.
"""

from __future__ import annotations

import asyncio
import logging
import math
import time
from collections import deque
from collections.abc import Callable
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import numpy as np

from ..core.types import QueryResult
from ..load_generator.inflight import fail_inflight
from ..load_generator.strategy import PhaseIssuerProtocol
from .adapter import METADATA_KEY
from .dataset import NSDFScanDataset
from .report import write_records

logger = logging.getLogger(__name__)

_TIME_KEYS = ("tell_s", "predict_s", "ask_s")


@dataclass(slots=True)
class ScanState:
    """Everything recorded for one scan. Arrays are filled in place."""

    index: int
    seed: int
    repeat: int
    startup: list[int]
    used: np.ndarray
    forecasts: np.ndarray
    stddevs: np.ndarray
    status: str = "pending"  # pending, running, acquired, failed, interrupted
    error: str | None = None
    error_kind: str | None = None
    session_id: str | None = None
    server: dict[str, Any] | None = None
    initialize_s: float = 0.0
    initialize_roundtrip_s: float = 0.0
    next_id: int | None = None
    requests: int = 0
    inflight_kind: str | None = None
    issue_ns: int = 0
    started_ns: int = 0
    ended_ns: int = 0
    closing: bool = False
    ended: bool = False
    closed_ns: int = 0
    # One entry per completed step: (point, value, round trip s, tell, predict, ask).
    steps: list[tuple[int, float, float, float, float, float]] = field(
        default_factory=list
    )


def _valid_time(value: Any) -> bool:
    return type(value) in (int, float) and math.isfinite(value) and value >= 0


def _check_available(site: Any, used: np.ndarray) -> None:
    """Same rule as NSDF ``reference.study.require_available``."""
    if (
        isinstance(site, bool)
        or not isinstance(site, int | np.integer)
        or not 0 <= site < len(used)
        or used[site]
    ):
        raise ValueError("Invalid or repeated candidate at measurement boundary")


class NSDFScanStrategy:
    """Issue NSDF scan requests; each answer decides the next request."""

    def __init__(self, dataset: NSDFScanDataset, target_concurrency: int) -> None:
        if dataset.coordinates is None or dataset.values is None:
            raise ValueError("NSDFScanDataset must be loaded before use")
        self._dataset = dataset
        self._cfg = dataset.config
        self._concurrency = target_concurrency
        self._coordinates = dataset.coordinates
        self._values = dataset.values
        self._budget = dataset.budget
        self._n_points = len(dataset.values)
        self._method = {
            "policy": self._cfg.method,
            "length_scale": self._cfg.length_scale,
            "alpha": self._cfg.alpha,
        }
        # Built once: every open request sends the same positions.
        self._coordinate_list = dataset.coordinates.tolist()

        self._session_on_sample_complete: Callable[[QueryResult], None] | None = None
        self._session_publisher: Any | None = None

        self._phase_issuer: PhaseIssuerProtocol | None = None
        self._loop: asyncio.AbstractEventLoop | None = None
        self._done: asyncio.Event | None = None
        self._scans: list[ScanState] = []
        self._pending: deque[int] = deque()
        self._inflight: dict[str, ScanState] = {}
        self._timers: dict[str, asyncio.TimerHandle] = {}
        self._running = 0
        self._stopping = False
        self._executed = False
        self._internal_error: BaseException | None = None
        self.first_issue_ns: int | None = None
        self.last_answer_ns: int | None = None

    # -- session wiring ---------------------------------------------------

    def bind_session(
        self,
        on_sample_complete: Callable[[QueryResult], None],
        publisher: Any,
    ) -> None:
        """Receive the session's composed completion callback and event publisher."""
        self._session_on_sample_complete = on_sample_complete
        self._session_publisher = publisher

    def on_query_complete(self, query_id: str) -> None:
        """No-op. Required by the LoadStrategy protocol."""

    # -- run ----------------------------------------------------------------

    async def execute(self, phase_issuer: PhaseIssuerProtocol) -> int:
        self._phase_issuer = phase_issuer
        self._loop = asyncio.get_running_loop()
        self._done = asyncio.Event()
        self._executed = True
        self._scans = [
            self._new_scan(i, row["seed"], row["repeat"])
            for i, row in enumerate(self._dataset.data or [])
        ]
        self._pending = deque(range(len(self._scans)))
        try:
            for _ in range(min(self._concurrency, len(self._scans))):
                self._start_next()
            self._signal_if_done()
            await self._done.wait()
        finally:
            for handle in self._timers.values():
                handle.cancel()
            self._timers.clear()
            for index in self._pending:
                scan = self._scans[index]
                scan.status = "interrupted"
                scan.error = "not started: run stopped"
            self._pending.clear()
            # The session cancels this task on Ctrl-C or a run timeout while
            # requests are still out. End those scans here; their late answers
            # are dropped because _inflight is empty.
            self._stopping = True
            for scan in list(self._inflight.values()):
                if scan.status == "running":
                    scan.status = "interrupted"
                    scan.error = (
                        f"run stopped while waiting for the {scan.inflight_kind} answer"
                    )
                self._end_scan(scan)
            self._inflight.clear()
        if self._internal_error is not None:
            raise self._internal_error
        return phase_issuer.issued_count

    def _new_scan(self, index: int, seed: int, repeat: int) -> ScanState:
        startup = (
            np.random.default_rng(seed)
            .choice(self._n_points, self._cfg.initial_points, replace=False)
            .tolist()
        )
        return ScanState(
            index=index,
            seed=seed,
            repeat=repeat,
            startup=[int(i) for i in startup],
            used=np.zeros(self._n_points, bool),
            forecasts=np.empty((0, 0)),
            stddevs=np.empty((0, 0)),
        )

    def _start_next(self) -> None:
        if self._stopping or not self._pending:
            return
        scan = self._scans[self._pending.popleft()]
        scan.status = "running"
        scan.forecasts = np.empty((self._budget, self._n_points))
        scan.stddevs = np.empty((self._budget, self._n_points))
        self._running += 1
        scan.started_ns = time.monotonic_ns()
        self._issue(
            scan,
            "open",
            {
                "op": "open",
                "coordinates": self._coordinate_list,
                "method": self._method,
                "seed": scan.seed,
            },
        )

    def _issue(self, scan: ScanState, kind: str, request: dict[str, Any]) -> None:
        assert self._phase_issuer is not None and self._loop is not None
        issue_ns = time.monotonic_ns()
        query_id = self._phase_issuer.issue(
            scan.index,
            data_override={"request": request},
            conversation_id=f"scan{scan.index}",
            turn=scan.requests,
        )
        if query_id is None:
            # The session is stopping (Ctrl-C, run timeout): send nothing more.
            self._stopping = True
            if scan.status == "running":
                scan.status = "interrupted"
                scan.error = f"run stopped before the {kind} request"
            self._end_scan(scan)
            return
        if self.first_issue_ns is None:
            self.first_issue_ns = issue_ns
        scan.requests += 1
        scan.inflight_kind = kind
        scan.issue_ns = issue_ns
        self._inflight[query_id] = scan
        self._timers[query_id] = self._loop.call_later(
            self._cfg.step_timeout_s, self._on_timeout, query_id
        )

    # -- answers ------------------------------------------------------------

    def on_sample_complete(self, result: QueryResult) -> None:
        """Route one answer. Errors here fail only that scan, never the run."""
        scan = self._inflight.pop(result.id, None)
        if scan is None:
            # Not ours or already timed out (the synthetic failure lands here).
            return
        try:
            self._handle(scan, result)
        except Exception as exc:  # noqa: BLE001 - any bug must not hang the run
            logger.exception("NSDF strategy failed on result %s", result.id)
            self._internal_failure(scan, exc)

    def _handle(self, scan: ScanState, result: QueryResult) -> None:
        timer = self._timers.pop(result.id, None)
        if timer is not None:
            timer.cancel()
        completed_ns = (
            result.completed_at
            if isinstance(result.completed_at, int)
            else time.monotonic_ns()
        )
        if self.last_answer_ns is None or completed_ns > self.last_answer_ns:
            self.last_answer_ns = completed_ns
        roundtrip_s = (completed_ns - scan.issue_ns) / 1e9
        kind = scan.inflight_kind
        scan.inflight_kind = None

        if kind == "close":
            self._end_scan(scan)
            return
        if scan.status != "running":
            # Failed while this request was in flight: finish the scan now.
            self._fail(scan, scan.error_kind or "internal", scan.error or "")
            return
        if result.error is not None:
            self._fail(scan, "error answer", str(result.error))
            return
        answer = result.metadata.get(METADATA_KEY)
        if not isinstance(answer, dict) or answer.get("op") != kind:
            self._fail(scan, "bad answer", f"expected a {kind} answer")
            return
        try:
            if kind == "open":
                self._on_open(scan, answer, roundtrip_s)
            else:
                self._on_step(scan, answer, roundtrip_s)
        except ValueError as exc:
            self._fail(scan, "bad answer", str(exc))

    def _on_open(
        self, scan: ScanState, answer: dict[str, Any], roundtrip_s: float
    ) -> None:
        scan.session_id = answer["session_id"]
        scan.initialize_s = answer["initialize_s"]
        scan.initialize_roundtrip_s = roundtrip_s
        scan.server = answer["server"]
        self._send_step(scan)

    def _send_step(self, scan: ScanState) -> None:
        i = len(scan.steps)
        idx = scan.startup[i] if i < len(scan.startup) else scan.next_id
        _check_available(idx, scan.used)
        assert idx is not None
        self._issue(
            scan,
            "step",
            {
                "op": "step",
                "session_id": scan.session_id,
                "step": i + 1,
                "candidate_id": int(idx),
                # The only read of the hidden map.
                "value": float(self._values[idx]),
                "select_next": i + 1 >= len(scan.startup) and i + 1 < self._budget,
            },
        )

    def _on_step(
        self, scan: ScanState, answer: dict[str, Any], roundtrip_s: float
    ) -> None:
        i = len(scan.steps)
        if answer["step"] != i + 1:
            raise ValueError("Endpoint returned an out-of-order exposure")
        times = [answer[k] for k in _TIME_KEYS]
        if not all(_valid_time(t) for t in times):
            raise ValueError("Endpoint returned invalid timing")
        forecast, stddev = answer["forecast"], answer["stddev"]
        if len(forecast) != self._n_points or len(stddev) != self._n_points:
            raise ValueError("Endpoint returned a forecast of the wrong length")
        idx = scan.startup[i] if i < len(scan.startup) else scan.next_id
        assert idx is not None
        scan.used[idx] = True
        next_id = answer["next_candidate_id"]
        # As in the NSDF runner, a step whose next point is invalid is not
        # recorded: check before storing.
        if i + 1 >= len(scan.startup) and i + 1 < self._budget:
            _check_available(next_id, scan.used)
        scan.forecasts[i] = forecast
        scan.stddevs[i] = stddev
        scan.steps.append(
            (int(idx), float(self._values[idx]), roundtrip_s, *times)  # type: ignore[arg-type]
        )
        scan.next_id = next_id
        if len(scan.steps) < self._budget:
            self._send_step(scan)
            return
        scan.status = "acquired"
        scan.ended_ns = time.monotonic_ns()
        self._send_close(scan)

    # -- failures and endings -------------------------------------------------

    def _fail(self, scan: ScanState, kind: str, message: str) -> None:
        if scan.status == "running":
            scan.status = "failed"
            scan.error_kind = kind
            scan.error = message
            scan.ended_ns = time.monotonic_ns()
        if scan.inflight_kind is not None or scan.ended:
            # A request is still in flight; its answer or timeout ends the scan.
            return
        if scan.session_id is not None and not scan.closing:
            self._send_close(scan)
        else:
            self._end_scan(scan)

    def _send_close(self, scan: ScanState) -> None:
        scan.closing = True
        self._issue(scan, "close", {"op": "close", "session_id": scan.session_id})

    def _end_scan(self, scan: ScanState) -> None:
        if scan.ended:
            return
        scan.ended = True
        scan.closed_ns = time.monotonic_ns()
        if scan.status == "running":
            scan.status = "interrupted"
            scan.error = scan.error or "run stopped"
        if scan.ended_ns == 0:
            scan.ended_ns = time.monotonic_ns()
        scan.inflight_kind = None
        self._running -= 1
        self._start_next()
        self._signal_if_done()

    def _signal_if_done(self) -> None:
        if (
            self._done is not None
            and self._running == 0
            and not self._inflight
            and (self._stopping or not self._pending)
        ):
            self._done.set()

    def _on_timeout(self, query_id: str) -> None:
        # Remove the request from our own map first, so the synthetic failure
        # that fail_inflight passes to the session callback is dropped above.
        scan = self._inflight.pop(query_id, None)
        self._timers.pop(query_id, None)
        if scan is None:
            return
        try:
            self._timeout(scan, query_id)
        except Exception as exc:  # noqa: BLE001 - any bug must not hang the run
            logger.exception("NSDF strategy failed on timeout of %s", query_id)
            self._internal_failure(scan, exc)

    def _timeout(self, scan: ScanState, query_id: str) -> None:
        kind = scan.inflight_kind
        scan.inflight_kind = None
        message = f"{kind} request timed out after {self._cfg.step_timeout_s}s"
        logger.warning("NSDF scan %d: %s (query=%s)", scan.index, message, query_id)
        fail_inflight(
            self._phase_issuer,
            self._session_publisher,
            self._session_on_sample_complete,
            query_id,
            error_type="NSDFRequestTimeout",
            error_message=message,
        )
        if kind == "close":
            self._end_scan(scan)
        else:
            self._fail(scan, "timeout", message)

    def _internal_failure(self, scan: ScanState, exc: BaseException) -> None:
        """Fail ``scan`` with kind ``internal``; if that fails too, stop the run."""
        try:
            self._fail(scan, "internal", f"{type(exc).__name__}: {exc}")
        except Exception as nested:  # noqa: BLE001 - last resort: end the run
            logger.exception("NSDF strategy could not recover; stopping the run")
            self._internal_error = nested
            self._stopping = True
            if self._done is not None:
                self._done.set()

    # -- results ----------------------------------------------------------------

    @property
    def scans(self) -> list[ScanState]:
        return self._scans

    def write_records(self, report_dir: Path) -> None:
        """Write the raw scan records under ``report_dir/nsdf``.

        Does nothing if ``execute()`` never ran.
        """
        if not self._executed:
            return
        write_records(self, report_dir)

    @property
    def dataset(self) -> NSDFScanDataset:
        return self._dataset

    @property
    def concurrency(self) -> int:
        return self._concurrency
