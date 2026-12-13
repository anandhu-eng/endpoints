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

"""Scorer for NSDF strain-map reconstruction (``eval_method: nsdf_reconstruction``)."""

from __future__ import annotations

import os
from typing import Any

from ..dataset_manager.dataset import Dataset
from ..exceptions import InputValidationError
from ..nsdf.dataset import NSDFScanDataset
from ..nsdf.report import score_records
from ..nsdf.scoring import DEFAULT_TARGETS, validate_targets
from .extractor import Extractor
from .scoring import Scorer

_EXTRAS = {"nrmse_targets", "max_nrmse"}


class NSDFReconstructionScorer(Scorer, scorer_id="nsdf_reconstruction"):
    """Scores the saved NSDF scan records against the client-side recorded map.

    The score is the mean final NRMSE over completed scans (lower is better), or
    ``None`` when no scan completed. Full per-step metrics, targets and the
    per-method summary are written to ``report_dir/nsdf/``.
    """

    REQUIRES_EXTRACTOR = False

    @classmethod
    def preflight(cls, extras: dict[str, Any]) -> None:
        unknown = set(extras) - _EXTRAS
        if unknown:
            raise InputValidationError(
                f"Unknown nsdf_reconstruction extras: {sorted(unknown)}"
            )
        try:
            validate_targets(list(extras.get("nrmse_targets", DEFAULT_TARGETS)))
        except ValueError as exc:
            raise InputValidationError(str(exc)) from exc
        gate = extras.get("max_nrmse")
        if gate is not None and (type(gate) not in (int, float) or gate <= 0):
            raise InputValidationError("max_nrmse must be a positive number or null")

    def __init__(
        self,
        dataset_name: str,
        dataset: Dataset,
        report_dir: os.PathLike,
        extractor: type[Extractor] | None = None,
        ground_truth_column: str | None = None,
        nrmse_targets: list[float] | tuple[float, ...] = DEFAULT_TARGETS,
        max_nrmse: float | None = None,
    ):
        super().__init__(
            dataset_name,
            dataset,
            report_dir,
            extractor=extractor,
            ground_truth_column=ground_truth_column,
        )
        if not isinstance(dataset, NSDFScanDataset):
            raise TypeError("nsdf_reconstruction needs an NSDF scan dataset")
        self._targets = validate_targets(list(nrmse_targets))
        self._max_nrmse = max_nrmse
        self._breakdown: dict[str, Any] | None = None

    def score_single_sample(self, value: str, ground_truth: str) -> float:
        raise NotImplementedError("nsdf_reconstruction scores whole scans")

    def score(self) -> tuple[float | None, int]:
        assert isinstance(self.dataset, NSDFScanDataset)
        assert self.dataset.values is not None
        accuracy = score_records(
            self.report_dir, self.dataset.values, self._targets, self._max_nrmse
        )
        self.complete = bool(accuracy["complete"])
        self._breakdown = {
            "direction": "lower is better",
            "metric": "mean final whole-map NRMSE over completed scans",
            "completed_scans": accuracy["completed_runs"],
            "planned_scans": accuracy["expected_runs"],
            "max_final_nrmse": accuracy["max_final_nrmse"],
            "quality_gate": accuracy["quality_gate"],
            "quality_pass": accuracy["quality_pass"],
            "results_dir": "nsdf",
        }
        return accuracy["mean_final_nrmse"], 1

    def score_breakdown(self) -> dict[str, Any] | None:
        return self._breakdown
