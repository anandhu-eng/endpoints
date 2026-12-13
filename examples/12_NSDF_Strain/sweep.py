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

"""Run several NSDF configs (maps x methods x concurrency) and merge the results.

One Endpoints run covers one map, one method and one concurrency. This script
writes one config per combination from a base config, runs each with
``inference-endpoint benchmark from-config``, and merges every
``nsdf/result_summary.json`` into ``sweep_summary.json``.

Exit code is 1 if any run failed, any scan failed or was interrupted, or a run
has no ``nsdf/result_summary.json`` (aborted runs skip scoring).

Example:
    python sweep.py --config nsdf_strain.yaml --out sweep \\
        --maps chess-d2-2 vulcan-d1 --methods ivr random --concurrency 1 2 4 8
"""

import argparse
import copy
import json
import shutil
import subprocess
import sys
from pathlib import Path

import yaml


def build_config(base: dict, map_name: str, method: str, concurrency: int) -> dict:
    cfg = copy.deepcopy(base)
    ds = cfg["datasets"][0]
    ds["name"] = map_name
    ds["path"] = str(Path(ds["path"]).with_name(f"{map_name}.npz"))
    ds["nsdf"]["method"] = method
    cfg["model_params"]["name"] = f"nsdf-rbf-{method}"
    cfg["name"] = f"nsdf-{map_name}-{method}-c{concurrency}"
    settings = cfg.setdefault("settings", {})
    settings.setdefault("load_pattern", {})["target_concurrency"] = concurrency
    client = settings.setdefault("client", {})
    client["max_connections"] = max(client.get("max_connections", 0), 2 * concurrency)
    return cfg


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--config", required=True, type=Path)
    parser.add_argument("--out", required=True, type=Path)
    parser.add_argument("--maps", nargs="+", required=True)
    parser.add_argument("--methods", nargs="+", required=True)
    parser.add_argument("--concurrency", nargs="+", type=int, default=[1])
    parser.add_argument(
        "--cli",
        default=shutil.which("inference-endpoint") or "inference-endpoint",
        help="Path to the inference-endpoint command",
    )
    args = parser.parse_args()

    base = yaml.safe_load(args.config.read_text())
    args.out.mkdir(parents=True, exist_ok=True)
    points = []
    rows = []
    ok = True
    for concurrency in args.concurrency:
        for map_name in args.maps:
            for method in args.methods:
                label = f"{map_name}-{method}-c{concurrency}"
                run_dir = args.out / label
                config_path = args.out / f"{label}.yaml"
                config_path.write_text(
                    yaml.safe_dump(
                        build_config(base, map_name, method, concurrency),
                        sort_keys=False,
                    )
                )
                print(f"== {label}", flush=True)
                with (args.out / f"{label}.log").open("w") as log:
                    code = subprocess.call(
                        [
                            args.cli,
                            "benchmark",
                            "from-config",
                            "--config",
                            str(config_path),
                            "--report-dir",
                            str(run_dir),
                        ],
                        stdout=log,
                        stderr=subprocess.STDOUT,
                    )
                summary_path = run_dir / "nsdf" / "result_summary.json"
                if code != 0 or not summary_path.exists():
                    print(
                        f"   FAILED (exit {code}, summary present: "
                        f"{summary_path.exists()})"
                    )
                    ok = False
                    points.append({"label": label, "status": "failed", "exit": code})
                    continue
                summary = json.loads(summary_path.read_text())
                # Covers failed, interrupted and evaluation-failed scans.
                bad = sum(r["status"] != "completed" for r in summary["runs"])
                if bad:
                    ok = False
                points.append(
                    {
                        "label": label,
                        "status": "ok" if not bad else "scan failures",
                        "map": map_name,
                        "method": method,
                        "concurrency": concurrency,
                        "report_dir": str(run_dir),
                        **{
                            k: summary[k]
                            for k in (
                                "elapsed_wall_s",
                                "completed_scans_per_s",
                                "acquisition_completed_runs",
                                "planned_runs",
                                "failed_runs",
                                "interrupted_runs",
                                "request_latency_s",
                            )
                        },
                    }
                )
                rows.extend(
                    {"concurrency": concurrency, **row}
                    for row in summary["by_scan_policy"]
                )
                print(
                    f"   {summary['acquisition_completed_runs']}/"
                    f"{summary['planned_runs']} scans, "
                    f"{summary['completed_scans_per_s']:.2f} scans/s",
                    flush=True,
                )
    (args.out / "sweep_summary.json").write_text(
        json.dumps({"points": points, "by_scan_policy": rows}, indent=2) + "\n"
    )
    print(f"Wrote {args.out / 'sweep_summary.json'}")
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
