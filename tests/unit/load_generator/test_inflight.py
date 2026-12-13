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

"""Tests for the shared request-timeout helpers in load_generator/inflight.py."""

import asyncio

import pytest
from inference_endpoint.core.record import ErrorEventType, EventRecord, SampleEventType
from inference_endpoint.core.types import QueryResult
from inference_endpoint.dataset_manager.agentic_inference_dataset import (
    ConversationMetadata,
    ConversationSampleEntry,
)
from inference_endpoint.load_generator.agentic_inference_strategy import (
    AgenticInferenceStrategy,
)
from inference_endpoint.load_generator.conversation_manager import ConversationManager
from inference_endpoint.load_generator.inflight import (
    fail_inflight,
    mark_inflight_failed,
    publish_synthetic_failure,
)


class _Issuer:
    """Phase issuer with the fields the helpers read."""

    def __init__(self) -> None:
        self.uuid_to_index: dict[str, int] = {}
        self.uuid_to_conv_info: dict[str, tuple[str, int | None]] = {}
        self.completed_uuids: set[str] = set()
        self.inflight = 0

    def track(self, query_id: str, conv: str, turn: int | None) -> None:
        self.uuid_to_index[query_id] = 0
        self.uuid_to_conv_info[query_id] = (conv, turn)
        self.inflight += 1

    def mark_inflight_complete(self) -> None:
        self.inflight -= 1

    def stop_performance_tracking(self) -> None:
        pass  # Only the agentic ordering test reaches this; nothing to track.


class _BareIssuer:
    """Knows the query but has no completed_uuids / uuid_to_conv_info."""

    def __init__(self) -> None:
        self.uuid_to_index = {"q": 0}
        self.inflight = 1

    def mark_inflight_complete(self) -> None:
        self.inflight -= 1


class _Publisher:
    def __init__(self, fail: bool = False) -> None:
        self.records: list[EventRecord] = []
        self.fail = fail

    def publish(self, record: EventRecord) -> None:
        if self.fail:
            raise RuntimeError("publisher down")
        self.records.append(record)


@pytest.mark.unit
def test_mark_inflight_failed_known_query():
    issuer = _Issuer()
    issuer.track("q1", "conv", 3)
    assert mark_inflight_failed(issuer, "q1") == ("conv", 3)
    assert issuer.inflight == 0
    assert issuer.completed_uuids == {"q1"}
    assert "q1" not in issuer.uuid_to_conv_info


@pytest.mark.unit
def test_mark_inflight_failed_unknown_query_changes_nothing():
    issuer = _Issuer()
    issuer.track("q1", "conv", 1)
    assert mark_inflight_failed(issuer, "other") == ("", None)
    assert issuer.inflight == 1
    assert issuer.completed_uuids == set()
    assert mark_inflight_failed(None, "q1") == ("", None)


@pytest.mark.unit
def test_mark_inflight_failed_tolerates_missing_fields():
    issuer = _BareIssuer()
    assert mark_inflight_failed(issuer, "q") == ("", None)
    assert issuer.inflight == 0
    # No uuid_to_index at all: nothing to mark.
    assert mark_inflight_failed(object(), "q") == ("", None)


@pytest.mark.unit
def test_fail_inflight_unknown_query_still_publishes():
    issuer = _Issuer()
    publisher = _Publisher()
    results: list[QueryResult] = []
    fail_inflight(issuer, publisher, results.append, "ghost", "Timeout", "late")
    assert [r.event_type for r in publisher.records] == [
        ErrorEventType.GENERIC,
        SampleEventType.COMPLETE,
    ]
    assert all(r.sample_uuid == "ghost" for r in publisher.records)
    assert all(r.conversation_id == "" and r.turn is None for r in publisher.records)
    assert len(results) == 1
    assert results[0].id == "ghost"
    assert results[0].error is not None
    assert results[0].error.error_type == "Timeout"
    assert results[0].error.error_message == "late"


@pytest.mark.unit
def test_fail_inflight_known_query_carries_conversation_info():
    issuer = _Issuer()
    issuer.track("q1", "scan0", 2)
    publisher = _Publisher()
    results: list[QueryResult] = []
    fail_inflight(issuer, publisher, results.append, "q1", "T", "m")
    assert issuer.completed_uuids == {"q1"}
    assert {(r.conversation_id, r.turn) for r in publisher.records} == {("scan0", 2)}
    assert publisher.records[0].data == results[0].error


@pytest.mark.unit
def test_fail_inflight_skips_none_publisher_and_callback():
    issuer = _Issuer()
    issuer.track("q1", "c", 1)
    fail_inflight(issuer, None, None, "q1", "T", "m")
    assert issuer.completed_uuids == {"q1"}
    publisher = _Publisher()
    publish_synthetic_failure(publisher, None, "q2", "", None, "T", "m")
    assert len(publisher.records) == 2
    results: list[QueryResult] = []
    publish_synthetic_failure(None, results.append, "q3", "", None, "T", "m")
    assert [r.id for r in results] == ["q3"]


@pytest.mark.unit
def test_publish_synthetic_failure_survives_failing_publisher_and_callback():
    results: list[QueryResult] = []
    publish_synthetic_failure(
        _Publisher(fail=True), results.append, "q", "", None, "T", "m"
    )
    assert [r.id for r in results] == ["q"]

    def _raise(_: QueryResult) -> None:
        raise RuntimeError("callback bug")

    publisher = _Publisher()
    publish_synthetic_failure(publisher, _raise, "q", "", None, "T", "m")
    assert len(publisher.records) == 2


@pytest.mark.unit
@pytest.mark.asyncio
async def test_agentic_timeout_marks_turn_failed_before_session_callback():
    conv_manager = ConversationManager()
    conv_manager.get_or_create("conv", expected_client_turns=1)
    metadata = ConversationMetadata(
        samples=[
            ConversationSampleEntry(conversation_id="conv", turn=1, sample_index=0)
        ],
        num_conversations=1,
        max_turns_per_conv=1,
        client_turns_per_conversation={"conv": 1},
    )
    strategy = AgenticInferenceStrategy(conv_manager, metadata)
    issuer = _Issuer()
    issuer.track("q", "conv", 1)
    seen_failed_turns: list[int] = []

    def _session_callback(result: QueryResult) -> None:
        state = conv_manager.get_state("conv")
        assert state is not None
        seen_failed_turns.append(state.failed_turns)

    publisher = _Publisher()
    strategy.bind_session(_session_callback, publisher)
    strategy._inflight["q"] = "conv"
    strategy._all_done = asyncio.Event()
    strategy._loop = asyncio.get_running_loop()
    strategy._phase_issuer = issuer  # type: ignore[assignment]

    strategy._handle_timeout("q", "conv")

    assert seen_failed_turns == [1]
    assert issuer.completed_uuids == {"q"}
    assert [r.event_type for r in publisher.records] == [
        ErrorEventType.GENERIC,
        SampleEventType.COMPLETE,
    ]
