# NSDF strain benchmark in the Endpoints client

This page describes how the Endpoints client runs the NSDF recorded-strain
benchmark
([nsdf-fabric/nsdf-mlperf-benchmark](https://github.com/nsdf-fabric/nsdf-mlperf-benchmark)).
The server route it needs, `POST /v1/scan`, is on that repo's
[`endpoints-scan-route`](https://github.com/nsdf-fabric/nsdf-mlperf-benchmark/tree/endpoints-scan-route)
branch, not yet merged into `main`.

## The workload

The benchmark rebuilds a strain map of a metal part from a small number of
measurements. Nine recorded maps exist (five X-ray maps from CHESS, four neutron
maps from VULCAN). The server under test holds a model and a method that picks
the next point to measure. The client holds the recorded map and plays the
instrument.

One **scan** is one map, one method, one seed and one repeat:

1. `open`: the client sends the point positions (no values), the method and the
   seed. The server creates a session.
2. Steps 1 to `initial_points`: the client picks the point from the seed and
   sends that point's recorded value.
3. Later steps: the server's last answer named the next point; the client sends
   that point's recorded value.
4. `close`: the server frees the session.

Every step answer holds the server's guess and uncertainty at every point, the
next point, and the server's own compute time. After the run, the client scores
every saved guess against the recorded map.

## How it fits the client

| Part                  | File                                     | What it does                                                                                    |
| --------------------- | ---------------------------------------- | ----------------------------------------------------------------------------------------------- |
| API type              | `core/types.py`                          | `api_type: nsdf_scan`, route `v1/scan`                                                          |
| Adapter               | `nsdf/adapter.py`                        | Encodes the request body; decodes the answer into typed structs in the worker                   |
| Config                | `config/schema.py`                       | `datasets[].nsdf` block (`NSDFConfig`), `load_pattern.type: closed_loop`, cross-field rules     |
| Dataset               | `nsdf/dataset.py`                        | Loads and checks one `.npz` map; one row per scan; keeps the map on the client                  |
| Load strategy         | `nsdf/strategy.py`                       | Runs `target_concurrency` scans at once; each answer decides the next request                   |
| Timeout helper        | `load_generator/inflight.py`             | Shared with the agentic strategy: marks a request done and reports a failed result              |
| Wiring                | `commands/benchmark/execute.py`          | Builds the strategy, sets the request count, calls `write_records` at the end of every run      |
| Scoring               | `nsdf/scoring.py`, `evaluation/nsdf_scorer.py` | NSDF metric functions (copied, with a drift test) and the `nsdf_reconstruction` scorer      |
| Results               | `nsdf/report.py`                         | Writes `report_dir/nsdf/` with NSDF file names and fields                                       |

The session, the HTTP workers, the transport and the metrics aggregator are
unchanged.

### Request count

The session stops once it has issued `n_samples_to_issue` requests. An NSDF run
sets it to `scans × (budget + 2)` (open, every step, close), which is the most a
run can issue. A scan that fails early issues fewer, so the bound never cuts a
scan short. Users may not set `n_samples_to_issue` or the issue durations.

### Timeouts and failures

Each request has a timer (`step_timeout_s`). When it fires the strategy removes
the request from its own list, reports a failed result through
`load_generator/inflight.py`, marks the scan failed with kind `timeout`, and
sends one `close`. A timeout on `open` sends no `close`, because the session ID
is not known yet; the server still creates that session when the late `open`
arrives, so restart the server after such a run as well. Other failure kinds:

| Kind           | Cause                                                                                      |
| -------------- | ------------------------------------------------------------------------------------------ |
| `error answer` | The server returned a non-200 status, or the answer could not be decoded                    |
| `bad answer`   | Wrong step number, invalid timing, wrong forecast length, or an invalid or repeated next point |
| `timeout`      | No answer within `step_timeout_s`                                                          |
| `internal`     | A bug in the strategy while handling an answer; only that scan fails                       |

A scan is never retried. If the session stops (Ctrl-C, run timeout), running
scans are marked `interrupted`, including scans that are waiting for an answer,
and nothing more is sent, not even `close`.
**Restart the NSDF server after an interrupted run** so the open sessions are
freed.

Failed scans do not change the exit code of a single run (as for other
workloads). The end-of-run log has a WARNING with the counts, the accuracy entry
has `complete: false`, and `examples/12_NSDF_Strain/sweep.py` exits non-zero.
A `bad answer` arrives as a normal HTTP 200 answer, so the normal Endpoints
summary counts it as a success ("Total samples failed" does not include it);
use the NSDF counts in `nsdf/performance.json`. A timed-out step is counted in
the normal Endpoints latency at the timeout value (as for agentic timeouts), but
not in the NSDF step latency.

## Results

`report_dir/nsdf/` follows the NSDF runner's file names and fields:

| File                                              | Contents                                                                                                         |
| ------------------------------------------------- | ---------------------------------------------------------------------------------------------------------------- |
| `scans/<map>/<method>/seed<N>-repeat<M>/events.jsonl` | One line per step: point, value, travel, instrument time, algorithm time, client overhead, round trip, server times, then accuracy metrics |
| `scans/.../forecasts.npz`                         | Guess and uncertainty at every step                                                                              |
| `scans/.../summary.json`                          | Per-scan totals, final NRMSE/RMSE, target crossings, status, error                                               |
| `endpoint_system.json`                            | Server versions, platform and threads                                                                            |
| `performance.json`                                | Scans per second, step latency p50/p90/p95, elapsed time                                                         |
| `result_summary.json`                             | NSDF-style summary: performance numbers, every scan, summary per map + method                                    |
| `accuracy_results.json`                           | Worst and mean final NRMSE, optional limit and pass flag                                                         |

Definitions (the same formulas as NSDF, except where noted):

- algorithm time = `initialize_s` + sum over steps of `tell_s + predict_s + ask_s`
  (reported by the server);
- client overhead = `max(0, open round trip − initialize_s)` + sum over steps of
  `max(0, round trip − server time)`;
- scans per second = completed scans / time from the first request to the last
  answer. The NSDF client times its whole thread pool instead, which also
  includes writing each scan's files, so its window is slightly longer;
- per-scan `wall_s` runs from the `open` request to the `close` answer. The NSDF
  client stops its clock before `close`;
- step latency percentiles use step requests only; a timed-out step is not
  counted.

The normal Endpoints report is also written. Its QPS and latency count every
request, including `open` (which includes model setup) and `close`, so they
differ from the NSDF numbers.

The round trip in Endpoints runs from just before the request is handed to the
worker process to when the answer is decoded back in the main process, so it
includes the hand-off between processes. The NSDF client also opens a new TCP
connection for every request, while Endpoints keeps connections open. Speed
numbers are therefore not equal to the NSDF client's.

`performance.json` also records the instrument timing profile that was used
(`instrument_profile`, with its `status`).

## Limits

- Number fields in the `nsdf` block are strict, as in NSDF: `true` or a number
  written as text is refused. Two YAML effects follow. PyYAML reads `1e-3` (no
  dot) as text, so write `1.0e-3`. Values filled from `${VAR}` are text, so these
  fields cannot be set from environment variables.
- One map and one method per run. `examples/12_NSDF_Strain/sweep.py` runs a set
  of runs and merges them.
- `settings.client.num_workers` must be 1, and `max_connections` at least
  `target_concurrency` (2× is advised: a timed-out request keeps its connection
  until the server answers).
- NumPy 2 or newer is required. The optional `bfcl` extra pins NumPy 1.26, so
  the two cannot share an environment.
- `submission_ref`, `audit` and warmup are not supported.
- The forecasts of every scan stay in memory until the end of the run (budget ×
  points × 16 bytes per scan: about 13 MB for a CHESS scan at `budget: all`),
  and `nsdf/` files are written after the run, while Ctrl-C is not handled. Large
  `budget: all` runs therefore take more memory and a few seconds more at the
  end.
- Requests carry no prompt, so the client logs one "ISL is unavailable" warning
  per run. There is no tokenizer; the tokenizer lookup for the model name fails
  with a warning, as for videogen.
- The copied NSDF functions in `nsdf/scoring.py` and the data files in
  `nsdf/data/` are checked against the NSDF package by
  `tests/unit/nsdf/test_scoring_drift.py`, which only runs where
  `nsdf_benchmark` is installed.
