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

"""Shared helpers for the NSDF tests: a tiny synthetic map and a trivial model.

The real NSDF maps are never read. ``install_map`` writes a small ``.npz`` and
replaces ``inference_endpoint.nsdf.dataset.manifest_record`` so the map's
checksum matches; other names still go to the packaged manifest.
"""

from __future__ import annotations

import threading
from pathlib import Path
from typing import Any

import numpy as np
import pytest
from inference_endpoint.config.schema import NSDFConfig
from inference_endpoint.nsdf import dataset as nsdf_dataset
from inference_endpoint.nsdf.dataset import NSDFScanDataset, array_digest

MAP_NAME = "test-map"
N_COLS, N_ROWS = 4, 3
N_POINTS = N_COLS * N_ROWS


def make_map() -> tuple[np.ndarray, np.ndarray]:
    """A 4 x 3 grid (mm) with distinct, non-constant values."""
    x = np.array(
        [[float(c), float(r)] for r in range(N_ROWS) for c in range(N_COLS)], float
    )
    y = 1e-3 * np.sin(np.arange(N_POINTS, dtype=float)) + 1e-4 * np.arange(N_POINTS)
    return x, y


def map_record(
    x: np.ndarray, y: np.ndarray, name: str = MAP_NAME, retained_rows: int | None = None
) -> dict[str, Any]:
    return {
        "name": name,
        "specimen": "T1",
        "instrument": "chess_xray",
        "retained_rows": len(x) if retained_rows is None else retained_rows,
        "content_sha256": array_digest(x, y),
    }


def install_map(
    monkeypatch: pytest.MonkeyPatch,
    path: Path,
    x: np.ndarray | None = None,
    y: np.ndarray | None = None,
    record: dict[str, Any] | None = None,
) -> Path:
    """Write ``x``/``y`` to ``path`` and register ``record`` in the manifest lookup."""
    if x is None or y is None:
        x, y = make_map()
    np.savez(path, x=x, y=y)
    rec = record if record is not None else map_record(*make_map())
    original = nsdf_dataset.manifest_record

    def _manifest_record(name: str) -> dict[str, Any]:
        return rec if name == rec["name"] else original(name)

    monkeypatch.setattr(nsdf_dataset, "manifest_record", _manifest_record)
    return path


def small_config(**overrides: Any) -> NSDFConfig:
    values: dict[str, Any] = {
        "seeds": (17, 42, 73),
        "budget": 5,
        "initial_points": 2,
        "step_timeout_s": 5.0,
    }
    values.update(overrides)
    return NSDFConfig(**values)


def loaded_dataset(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path, **overrides: Any
) -> NSDFScanDataset:
    path = install_map(monkeypatch, tmp_path / "map.npz")
    dataset = NSDFScanDataset(path, MAP_NAME, small_config(**overrides))
    dataset.load()
    return dataset


class FakeNSDFModel:
    """Trivial scan server: forecast = mean of observed, next = lowest unused id."""

    def __init__(self) -> None:
        self._lock = threading.Lock()
        self._sessions: dict[str, dict[str, Any]] = {}
        self._count = 0
        self.ops: list[str] = []

    def answer(self, request: dict[str, Any]) -> dict[str, Any]:
        with self._lock:
            op = request["op"]
            self.ops.append(op)
            if op == "open":
                session_id = f"s{self._count}"
                self._count += 1
                self._sessions[session_id] = {
                    "n": len(request["coordinates"]),
                    "ids": [],
                    "values": [],
                }
                return {
                    "op": "open",
                    "session_id": session_id,
                    "initialize_s": 0.001,
                    "server": {"name": "fake-nsdf"},
                }
            if op == "step":
                session_id = request["session_id"]
                state = self._sessions[session_id]
                state["ids"].append(request["candidate_id"])
                state["values"].append(request["value"])
                n = state["n"]
                mean = float(np.mean(state["values"]))
                next_id = None
                if request["select_next"]:
                    used = set(state["ids"])
                    next_id = next(i for i in range(n) if i not in used)
                return {
                    "op": "step",
                    "session_id": session_id,
                    "step": request["step"],
                    "forecast": [mean] * n,
                    "stddev": [1.0] * n,
                    "next_candidate_id": next_id,
                    "tell_s": 0.0001,
                    "predict_s": 0.0002,
                    "ask_s": 0.0003,
                }
            if op == "close":
                self._sessions.pop(request["session_id"], None)
                return {"op": "close", "closed": True}
            raise ValueError(f"unknown op {op!r}")

    @property
    def open_sessions(self) -> int:
        with self._lock:
            return len(self._sessions)
