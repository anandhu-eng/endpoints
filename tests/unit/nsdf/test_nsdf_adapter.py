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

"""Tests for NSDFScanAdapter: request encoding and typed answer decoding."""

import json

import msgspec
import pytest
from inference_endpoint.config.schema import ModelParams
from inference_endpoint.core.types import Query
from inference_endpoint.nsdf.adapter import (
    METADATA_KEY,
    NSDFScanAccumulator,
    NSDFScanAdapter,
)

_OPEN = {
    "op": "open",
    "session_id": "s0",
    "initialize_s": 0.5,
    "server": {"name": "fake", "version": 1},
}
_STEP = {
    "op": "step",
    "session_id": "s0",
    "step": 3,
    "forecast": [0.1, 0.2],
    "stddev": [1.0, 2.0],
    "next_candidate_id": 1,
    "tell_s": 0.01,
    "predict_s": 0.02,
    "ask_s": 0.03,
}
_CLOSE = {"op": "close", "closed": True}

_REQUESTS = [
    {"op": "open", "coordinates": [[0.0, 1.0]], "method": {"policy": "ivr"}, "seed": 3},
    {
        "op": "step",
        "session_id": "s0",
        "step": 1,
        "candidate_id": 0,
        "value": 0.25,
        "select_next": False,
    },
    {"op": "close", "session_id": "s0"},
]


@pytest.mark.unit
@pytest.mark.parametrize("request_body", _REQUESTS, ids=lambda r: r["op"])
def test_encode_query_sends_the_request_verbatim(request_body):
    query = Query(id="q", data={"request": request_body})
    encoded = NSDFScanAdapter.encode_query(query, include_usage=True)
    assert json.loads(encoded) == request_body
    assert encoded == NSDFScanAdapter.encode_query(query, include_usage=False)


@pytest.mark.unit
@pytest.mark.parametrize("answer", [_OPEN, _STEP, _CLOSE], ids=lambda a: a["op"])
def test_decode_round_trip(answer):
    result = NSDFScanAdapter.decode_response(json.dumps(answer).encode(), "q7")
    assert result.id == "q7"
    assert result.error is None
    assert result.metadata[METADATA_KEY] == answer


@pytest.mark.unit
def test_decode_step_without_next_candidate():
    answer = dict(_STEP, next_candidate_id=None)
    result = NSDFScanAdapter.decode_response(json.dumps(answer).encode(), "q")
    assert result.metadata[METADATA_KEY]["next_candidate_id"] is None


@pytest.mark.unit
@pytest.mark.parametrize(
    "body",
    [
        b"not json",
        json.dumps({"op": "unknown"}).encode(),
        json.dumps({"session_id": "s0"}).encode(),  # no tag
        json.dumps({k: v for k, v in _STEP.items() if k != "forecast"}).encode(),
        json.dumps(dict(_STEP, forecast="oops")).encode(),
        json.dumps(dict(_STEP, step="3")).encode(),
        json.dumps(dict(_OPEN, initialize_s="fast")).encode(),
        json.dumps(dict(_CLOSE, closed="yes")).encode(),
    ],
    ids=[
        "not-json",
        "unknown-op",
        "no-op",
        "missing-field",
        "forecast-not-list",
        "step-not-int",
        "initialize-not-number",
        "closed-not-bool",
    ],
)
def test_decode_rejects_malformed_answers(body):
    # The worker turns any decode exception into an error QueryResult.
    with pytest.raises((msgspec.DecodeError, msgspec.ValidationError)):
        NSDFScanAdapter.decode_response(body, "q")


@pytest.mark.unit
def test_adapter_has_no_transforms_and_no_sse():
    assert NSDFScanAdapter.dataset_transforms(ModelParams(name="m")) == []
    with pytest.raises(NotImplementedError):
        NSDFScanAdapter.decode_sse_message(b"{}")


@pytest.mark.unit
def test_accumulator_refuses_streaming():
    acc = NSDFScanAccumulator("q", stream_all_chunks=False)
    assert acc.add_chunk({"x": 1}) is None
    with pytest.raises(RuntimeError, match="non-streaming"):
        acc.get_final_output()
