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

"""Adapter for the NSDF scan endpoint (``POST /v1/scan``).

The request body is built by ``NSDFScanStrategy`` and carried in
``query.data["request"]``. The answer is decoded into a typed struct here, in
the worker process, so a malformed answer becomes an error result before it
reaches the strategy. The decoded answer travels in
``QueryResult.metadata["nsdf"]``.
"""

from __future__ import annotations

from typing import TYPE_CHECKING, Any, Literal

import msgspec

from inference_endpoint.core.types import (
    Query,
    QueryResult,
    StreamChunk,
    TextModelOutput,
)
from inference_endpoint.endpoint_client.adapter_protocol import HttpRequestAdapter

if TYPE_CHECKING:
    from inference_endpoint.config.schema import ModelParams
    from inference_endpoint.dataset_manager.transforms import Transform

METADATA_KEY = "nsdf"


class OpenAnswer(msgspec.Struct, tag="open", tag_field="op", frozen=True):  # type: ignore[call-arg]
    session_id: str
    initialize_s: float
    server: dict[str, Any]


class StepAnswer(msgspec.Struct, tag="step", tag_field="op", frozen=True):  # type: ignore[call-arg]
    session_id: str
    step: int
    forecast: list[float]
    stddev: list[float]
    next_candidate_id: int | None
    tell_s: float
    predict_s: float
    ask_s: float


class CloseAnswer(msgspec.Struct, tag="close", tag_field="op", frozen=True):  # type: ignore[call-arg]
    closed: bool


Answer = OpenAnswer | StepAnswer | CloseAnswer
_DECODER = msgspec.json.Decoder(Answer)
_ENCODER = msgspec.json.Encoder()
_EMPTY_OUTPUT = TextModelOutput(output="")

OpKind = Literal["open", "step", "close"]


class NSDFScanAdapter(HttpRequestAdapter):
    """Encode one scan request; decode and type-check one scan answer."""

    @classmethod
    def dataset_transforms(cls, model_params: ModelParams) -> list[Transform]:
        # Rows are scan identities built by NSDFScanDataset, not prompts.
        return []

    @classmethod
    def encode_query(cls, query: Query, *, include_usage: bool) -> bytes:
        """Encode ``query.data["request"]``. ``include_usage`` does not apply."""
        return _ENCODER.encode(query.data["request"])

    @classmethod
    def decode_response(cls, response_bytes: bytes, query_id: str) -> QueryResult:
        answer = _DECODER.decode(response_bytes)
        return QueryResult(
            id=query_id,
            response_output=_EMPTY_OUTPUT,
            metadata={METADATA_KEY: msgspec.to_builtins(answer)},
        )

    @classmethod
    def decode_sse_message(cls, json_bytes: bytes) -> Any:
        raise NotImplementedError("NSDFScanAdapter does not use SSE streaming")


class NSDFScanAccumulator:
    """SSE accumulator stub for the HTTPClientConfig contract.

    NSDF scan requests are never streamed (no ``stream`` key in the request
    data), so ``get_final_output`` raises rather than report an empty success.
    """

    def __init__(self, query_id: str, stream_all_chunks: bool) -> None:
        self.query_id = query_id

    def add_chunk(self, delta: Any) -> StreamChunk | None:
        return None

    def get_final_output(self) -> QueryResult:
        raise RuntimeError(
            "NSDFScanAccumulator.get_final_output called: NSDF scan requests are "
            "non-streaming."
        )
