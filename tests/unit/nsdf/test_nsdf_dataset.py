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

"""Tests for NSDFScanDataset: map checks, scan rows and the request bound."""

import numpy as np
import pytest
from inference_endpoint.exceptions import SetupError
from inference_endpoint.nsdf.dataset import (
    NSDFScanDataset,
    array_digest,
    check_profile,
    instrument_profile,
    manifest_record,
)

from tests.nsdf_helpers import (
    MAP_NAME,
    N_POINTS,
    install_map,
    loaded_dataset,
    make_map,
    map_record,
    small_config,
)


@pytest.mark.unit
def test_loads_small_map(monkeypatch, tmp_path):
    dataset = loaded_dataset(monkeypatch, tmp_path)
    x, y = make_map()
    assert dataset.coordinates is not None and dataset.values is not None
    np.testing.assert_array_equal(dataset.coordinates, x)
    np.testing.assert_array_equal(dataset.values, y)
    assert not dataset.coordinates.flags.writeable
    assert not dataset.values.flags.writeable
    assert dataset.budget == 5
    assert dataset.record["name"] == MAP_NAME
    # chess_xray profile from the packaged beam-time.json; settling defaults to 0.
    assert dataset.profile == {
        "exposure_s": 10.0,
        "movement_s_per_cm": 1.5,
        "settling_s": 0.0,
    }


@pytest.mark.unit
def test_scan_rows_are_seeds_outer_repeats_inner(monkeypatch, tmp_path):
    dataset = loaded_dataset(monkeypatch, tmp_path, seeds=(5, 3), repeats=3)
    assert dataset.num_samples() == 6
    assert dataset.data == [
        {"seed": 5, "repeat": 0},
        {"seed": 5, "repeat": 1},
        {"seed": 5, "repeat": 2},
        {"seed": 3, "repeat": 0},
        {"seed": 3, "repeat": 1},
        {"seed": 3, "repeat": 2},
    ]


@pytest.mark.unit
def test_request_bound_is_open_steps_close_per_scan(monkeypatch, tmp_path):
    dataset = loaded_dataset(monkeypatch, tmp_path, seeds=(1, 2), repeats=2)
    assert dataset.request_bound() == 4 * (5 + 2)


@pytest.mark.unit
def test_budget_all_uses_every_point(monkeypatch, tmp_path):
    dataset = loaded_dataset(monkeypatch, tmp_path, budget="all")
    assert dataset.budget == N_POINTS
    assert dataset.request_bound() == 3 * (N_POINTS + 2)


@pytest.mark.unit
def test_custom_instrument_profile(monkeypatch, tmp_path):
    profile = {
        "status": "scenario",
        "exposure_s": 1,
        "movement_s_per_cm": 0.5,
        "settling_s": 0.25,
    }
    dataset = loaded_dataset(monkeypatch, tmp_path, instrument_profile=profile)
    assert dataset.profile == {
        "exposure_s": 1.0,
        "movement_s_per_cm": 0.5,
        "settling_s": 0.25,
    }
    assert dataset.profile_record == {
        **dataset.profile,
        "status": "scenario",
        "description": None,
    }


@pytest.mark.unit
def test_default_profile_record_keeps_status(monkeypatch, tmp_path):
    dataset = loaded_dataset(monkeypatch, tmp_path)
    assert dataset.profile_record["status"] == "estimated"
    assert dataset.profile_record["settling_s"] == 0.0


@pytest.mark.unit
def test_load_is_idempotent_unless_forced(monkeypatch, tmp_path):
    dataset = loaded_dataset(monkeypatch, tmp_path)
    rows = dataset.data
    dataset.load()
    assert dataset.data is rows
    dataset.load(force=True)
    assert dataset.data is not rows and dataset.data == rows


@pytest.mark.unit
def test_rejects_unknown_map(monkeypatch, tmp_path):
    path = install_map(monkeypatch, tmp_path / "map.npz")
    dataset = NSDFScanDataset(path, "no-such-map", small_config())
    with pytest.raises(SetupError, match="Unknown NSDF map"):
        dataset.load()


@pytest.mark.unit
def test_rejects_wrong_checksum(monkeypatch, tmp_path):
    x, y = make_map()
    other = y.copy()
    other[0] += 1e-6
    path = install_map(
        monkeypatch, tmp_path / "map.npz", x, other, record=map_record(x, y)
    )
    with pytest.raises(SetupError, match="checksum mismatch"):
        NSDFScanDataset(path, MAP_NAME, small_config()).load()


@pytest.mark.unit
def test_rejects_map_from_real_manifest_with_wrong_content(monkeypatch, tmp_path):
    # A real manifest name with tiny synthetic content fails the shape check.
    path = tmp_path / "map.npz"
    np.savez(path, x=make_map()[0], y=make_map()[1])
    with pytest.raises(SetupError, match="Invalid recorded map"):
        NSDFScanDataset(path, "chess-a2-1", small_config()).load()


@pytest.mark.unit
@pytest.mark.parametrize("kind", ["not-npz", "missing-x", "empty", "truncated"])
def test_rejects_file_that_is_not_a_map(monkeypatch, tmp_path, kind):
    path = install_map(monkeypatch, tmp_path / "map.npz")
    if kind == "not-npz":
        path.write_text("x,y\n1,2\n")
    elif kind == "missing-x":
        np.savez(path, y=make_map()[1])
    elif kind == "empty":
        path.write_bytes(b"")
    else:
        path.write_bytes(path.read_bytes()[:60])
    with pytest.raises(SetupError, match="is not an NSDF map file"):
        NSDFScanDataset(path, MAP_NAME, small_config()).load()


def _bad_maps() -> list[tuple[str, np.ndarray, np.ndarray]]:
    x, y = make_map()
    dup = x.copy()
    dup[1] = dup[0]
    nan_y = y.copy()
    nan_y[2] = np.nan
    inf_x = x.copy()
    inf_x[0, 0] = np.inf
    return [
        ("constant-values", x, np.full(len(x), 0.5)),
        ("duplicate-points", dup, y),
        ("nan-value", x, nan_y),
        ("inf-coordinate", inf_x, y),
        ("three-columns", np.hstack([x, x[:, :1]]), y),
        ("short-values", x, y[:-1]),
    ]


@pytest.mark.unit
@pytest.mark.parametrize(
    "x, y", [(x, y) for _, x, y in _bad_maps()], ids=[n for n, _, _ in _bad_maps()]
)
def test_rejects_bad_map_content(monkeypatch, tmp_path, x, y):
    record = map_record(x, y, retained_rows=N_POINTS)
    path = install_map(monkeypatch, tmp_path / "map.npz", x, y, record=record)
    with pytest.raises(SetupError, match="Invalid recorded map"):
        NSDFScanDataset(path, MAP_NAME, small_config()).load()


@pytest.mark.unit
def test_rejects_row_count_other_than_manifest(monkeypatch, tmp_path):
    x, y = make_map()
    record = map_record(x, y, retained_rows=N_POINTS + 1)
    path = install_map(monkeypatch, tmp_path / "map.npz", x, y, record=record)
    with pytest.raises(SetupError, match="Invalid recorded map"):
        NSDFScanDataset(path, MAP_NAME, small_config()).load()


@pytest.mark.unit
def test_rejects_budget_larger_than_map(monkeypatch, tmp_path):
    path = install_map(monkeypatch, tmp_path / "map.npz")
    config = small_config(budget=N_POINTS + 1)
    with pytest.raises(SetupError, match="do not fit map"):
        NSDFScanDataset(path, MAP_NAME, config).load()


@pytest.mark.unit
def test_rejects_initial_points_larger_than_map_with_budget_all(monkeypatch, tmp_path):
    path = install_map(monkeypatch, tmp_path / "map.npz")
    config = small_config(budget="all", initial_points=N_POINTS + 1)
    with pytest.raises(SetupError, match="do not fit map"):
        NSDFScanDataset(path, MAP_NAME, config).load()


@pytest.mark.unit
def test_rejects_pickled_npz(monkeypatch, tmp_path):
    path = install_map(monkeypatch, tmp_path / "map.npz")
    np.savez(path, x=np.array([{"a": 1}], dtype=object), y=make_map()[1])
    with pytest.raises(SetupError, match="is not an NSDF map file.*allow_pickle"):
        NSDFScanDataset(path, MAP_NAME, small_config()).load()


@pytest.mark.unit
def test_cannot_be_salted(monkeypatch, tmp_path):
    with pytest.raises(SetupError, match="salted"):
        loaded_dataset(monkeypatch, tmp_path).validate_saltable()


@pytest.mark.unit
def test_packaged_manifest_and_profiles():
    record = manifest_record("vulcan-d4")
    assert record["instrument"] == "vulcan_neutron"
    assert record["retained_rows"] == 273
    assert instrument_profile("vulcan_neutron")["exposure_s"] == 600.0
    with pytest.raises(SetupError, match="No NSDF timing profile"):
        instrument_profile("synchrotron")


@pytest.mark.unit
@pytest.mark.parametrize(
    "profile",
    [
        {"movement_s_per_cm": 1.0},
        {"exposure_s": 0, "movement_s_per_cm": 1.0},
        {"exposure_s": 1.0, "movement_s_per_cm": -1.0},
        {"exposure_s": float("nan"), "movement_s_per_cm": 1.0},
        {"exposure_s": True, "movement_s_per_cm": 1.0},
        {"exposure_s": "1", "movement_s_per_cm": 1.0},
        {"exposure_s": 1.0, "movement_s_per_cm": 1.0, "settling_s": -0.1},
    ],
)
def test_check_profile_rejects(profile):
    with pytest.raises(SetupError, match="Invalid"):
        check_profile(profile)


@pytest.mark.unit
def test_array_digest_depends_on_content_and_shape():
    x, y = make_map()
    assert array_digest(x, y) == array_digest(x.astype(np.float32).astype(float), y)
    assert array_digest(x, y) != array_digest(x[:-1], y[:-1])
    assert array_digest(x, y) != array_digest(x, y[::-1])
