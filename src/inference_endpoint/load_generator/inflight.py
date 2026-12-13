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

"""Helpers for strategies that give up on a request the server has not answered.

A strategy that times out a request must do two things:

1. tell the ``PhaseIssuer`` the request is done, so the session drops the late
   answer if it ever arrives (``mark_inflight_failed``);
2. report a failed result to the event log and the session callback, so the
   request is counted as an error (``publish_synthetic_failure``).

``fail_inflight`` does both. The checks are tolerant (``hasattr``, ``None``
publisher or callback) because test fakes do not have every field.
"""

from __future__ import annotations

import logging
import time
from collections.abc import Callable
from typing import Any

from ..core.record import ErrorEventType, EventRecord, SampleEventType
from ..core.types import ErrorData, QueryResult

logger = logging.getLogger(__name__)


def mark_inflight_failed(phase_issuer: Any, query_id: str) -> tuple[str, int | None]:
    """Mark ``query_id`` as finished in the phase issuer.

    Returns the ``(conversation_id, turn)`` the request was issued with, or
    ``("", None)`` when the issuer does not know the request.
    """
    conv_id: str = ""
    turn: int | None = None
    if (
        phase_issuer is not None
        and hasattr(phase_issuer, "uuid_to_index")
        and query_id in phase_issuer.uuid_to_index
    ):
        phase_issuer.mark_inflight_complete()
        if hasattr(phase_issuer, "completed_uuids"):
            phase_issuer.completed_uuids.add(query_id)
        if hasattr(phase_issuer, "uuid_to_conv_info"):
            conv_id, turn = phase_issuer.uuid_to_conv_info.pop(query_id, ("", None))
    return conv_id, turn


def publish_synthetic_failure(
    publisher: Any | None,
    on_sample_complete: Callable[[QueryResult], None] | None,
    query_id: str,
    conv_id: str,
    turn: int | None,
    error_type: str,
    error_message: str,
) -> None:
    """Publish ERROR + COMPLETE events and pass a failed result to the session."""
    synthetic_result = QueryResult(
        id=query_id,
        error=ErrorData(error_type=error_type, error_message=error_message),
    )
    if publisher is not None:
        try:
            publisher.publish(
                EventRecord(
                    event_type=ErrorEventType.GENERIC,
                    timestamp_ns=time.monotonic_ns(),
                    sample_uuid=query_id,
                    data=synthetic_result.error,
                    conversation_id=conv_id,
                    turn=turn,
                )
            )
            publisher.publish(
                EventRecord(
                    event_type=SampleEventType.COMPLETE,
                    timestamp_ns=time.monotonic_ns(),
                    sample_uuid=query_id,
                    data=None,
                    conversation_id=conv_id,
                    turn=turn,
                )
            )
        except Exception:
            logger.exception(
                "Failed to publish synthetic-failure EventRecords (query=%s)",
                query_id,
            )
    if on_sample_complete is not None:
        try:
            on_sample_complete(synthetic_result)
        except Exception:
            logger.exception(
                "on_sample_complete callback raised for synthetic failure (query=%s)",
                query_id,
            )


def fail_inflight(
    phase_issuer: Any,
    publisher: Any | None,
    on_sample_complete: Callable[[QueryResult], None] | None,
    query_id: str,
    error_type: str,
    error_message: str,
) -> None:
    """Mark ``query_id`` done in the issuer, then publish a failed result for it."""
    conv_id, turn = mark_inflight_failed(phase_issuer, query_id)
    publish_synthetic_failure(
        publisher,
        on_sample_complete,
        query_id,
        conv_id,
        turn,
        error_type=error_type,
        error_message=error_message,
    )
