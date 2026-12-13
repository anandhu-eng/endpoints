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

"""One NSDF recorded strain map, held on the client.

Each row is one scan identity (seed, repeat). The recorded map itself
(``coordinates`` and ``values``) stays on this object: only point positions
and one value per measurement are ever sent to the server.
"""

from __future__ import annotations

import hashlib
import io
import json
import math
import zipfile
from importlib.resources import files
from pathlib import Path
from typing import Any

import numpy as np

from ..config.schema import NSDFConfig
from ..dataset_manager.dataset import Dataset
from ..exceptions import SetupError

_PROFILE_KEYS = ("exposure_s", "movement_s_per_cm", "settling_s")


def _read_package_json(name: str) -> Any:
    return json.loads(files(__package__).joinpath("data", name).read_text())


def manifest_record(name: str) -> dict[str, Any]:
    """The NSDF manifest entry for map ``name``."""
    for record in _read_package_json("manifest.json")["datasets"]:
        if record["name"] == name:
            return record
    raise SetupError(f"Unknown NSDF map: {name!r}")


def instrument_profile(instrument: str) -> dict[str, Any]:
    """The NSDF timing profile for ``instrument`` (from beam-time.json)."""
    profiles = _read_package_json("beam-time.json")["profiles"]
    if instrument not in profiles:
        raise SetupError(f"No NSDF timing profile for instrument {instrument!r}")
    return dict(profiles[instrument])


def check_profile(profile: dict[str, Any]) -> dict[str, float]:
    """Return the three timing numbers, rejecting missing or invalid values."""
    out: dict[str, float] = {}
    for key in _PROFILE_KEYS:
        value = profile.get(key, 0.0) if key == "settling_s" else profile.get(key)
        if (
            type(value) not in (int, float)
            or not math.isfinite(value)
            or value < 0
            or (key == "exposure_s" and value == 0)
        ):
            raise SetupError(f"Invalid {key} in NSDF instrument profile")
        out[key] = float(value)
    return out


def array_digest(x: np.ndarray, y: np.ndarray) -> str:
    """Content checksum, same as NSDF ``recorded_strain.loader.array_digest``."""
    result = hashlib.sha256()
    for value in (x, y):
        value = np.ascontiguousarray(value, dtype="<f8")
        result.update(str(value.shape).encode())
        result.update(value.tobytes())
    return result.hexdigest()


class NSDFScanDataset(Dataset, register=False):
    """Scan list for one map, plus the hidden recorded map."""

    def __init__(self, path: str | Path, map_name: str, config: NSDFConfig) -> None:
        super().__init__(dataframe=None)
        self.path = Path(path)
        self.map_name = map_name
        self.config = config
        self.coordinates: np.ndarray | None = None
        self.values: np.ndarray | None = None
        self.record: dict[str, Any] = {}
        self.profile: dict[str, float] = {}
        self.profile_record: dict[str, Any] = {}
        self.budget: int = 0

    def load(
        self,
        adapter: Any = None,
        api_type: Any = None,
        model_params: Any = None,
        force: bool = False,
    ) -> None:
        """Read and check the map, then build one row per scan.

        Raises:
            SetupError: wrong NumPy version, unknown map, bad file content,
                checksum mismatch, or a budget the map cannot hold.
        """
        if not force and self.data is not None:
            return
        if int(np.__version__.split(".")[0]) < 2:
            raise SetupError(
                "NSDF runs need NumPy 2 or newer to match the NSDF reference "
                f"(found {np.__version__})"
            )
        record = manifest_record(self.map_name)
        raw = self.path.read_bytes()
        try:
            with np.load(io.BytesIO(raw), allow_pickle=False) as data:
                x = np.asarray(data["x"], float)
                y = np.asarray(data["y"], float)
        except (OSError, ValueError, KeyError, EOFError, zipfile.BadZipFile) as exc:
            raise SetupError(
                f"{self.path} is not an NSDF map file (.npz with arrays x and y): {exc}"
            ) from exc
        if (
            x.shape != (record["retained_rows"], 2)
            or y.shape != (len(x),)
            or not np.isfinite(x).all()
            or not np.isfinite(y).all()
            or len(np.unique(x, axis=0)) != len(x)
            or np.ptp(y) == 0
        ):
            raise SetupError(f"Invalid recorded map: {self.map_name}")
        if array_digest(x, y) != record["content_sha256"]:
            raise SetupError(f"Map content checksum mismatch: {self.map_name}")
        x.setflags(write=False)
        y.setflags(write=False)

        cfg = self.config
        budget = cfg.budget if isinstance(cfg.budget, int) else len(x)
        if not 1 <= cfg.initial_points <= budget <= len(x):
            raise SetupError(
                f"nsdf budget {budget} and initial_points {cfg.initial_points} "
                f"do not fit map {self.map_name} ({len(x)} points)"
            )
        profile = (
            cfg.instrument_profile.model_dump()
            if cfg.instrument_profile is not None
            else instrument_profile(record["instrument"])
        )

        self.coordinates = x
        self.values = y
        self.record = record
        self.profile = check_profile(profile)
        # The full profile (status and description too), written to the report.
        self.profile_record = {**profile, **self.profile}
        self.budget = budget
        # Same order as the NSDF runner: seeds outer, repeats inner.
        self.data = [
            {"seed": seed, "repeat": repeat}
            for seed in cfg.seeds
            for repeat in range(cfg.repeats)
        ]

    def request_bound(self) -> int:
        """Most requests a run can issue: open + ``budget`` steps + close per scan."""
        return self.num_samples() * (self.budget + 2)

    def validate_saltable(self) -> None:
        raise SetupError("NSDF scan datasets cannot be salted")
