# NSDF recorded-strain benchmark

Runs the NSDF strain-map benchmark
([nsdf-fabric/nsdf-mlperf-benchmark, branch `endpoints-scan-route`](https://github.com/nsdf-fabric/nsdf-mlperf-benchmark/tree/endpoints-scan-route))
with the Endpoints client. See [docs/nsdf/DESIGN.md](../../docs/nsdf/DESIGN.md)
for how it works inside Endpoints.

## What this benchmark is

**Task.** Rebuild a full strain map of a metal part from a small number of
measurements. Real beam time is expensive (about 10 s per X-ray measurement,
600 s per neutron measurement), so the aim is to measure few spots and still
know the strain everywhere. The maps were already measured in full; the
benchmark replays them and reveals a spot's recorded value only once it is
chosen.

**Words used.**

| Word  | Meaning                                                                  |
| ----- | ------------------------------------------------------------------------ |
| Part  | A physical piece of metal: A2, D1, D2 or D4.                             |
| Map   | One full scan of one part by one instrument. One sample in the dataset.  |
| Point | One spot on a part (a 2D position in mm) with its recorded strain value. |
| Scan  | One run over one map with one method, one seed and one repeat: 64 steps. |

**Data.** 9 maps of 4 parts. Five X-ray maps from CHESS (601 to 897 points;
part D4 was scanned twice) and four neutron maps from VULCAN (273 points each).

**Model.** A Gaussian process (RBF kernel, `length_scale` 0.2, `alpha` 0.1)
guesses the strain at every point, and how unsure it is, from the points
measured so far. With `track: reference` these settings are fixed.

**Methods** (`nsdf.method`) decide which point to measure next:

| Method          | Picks the point that ...                                            |
| --------------- | ------------------------------------------------------------------- |
| `random`        | is chosen at random among the unmeasured points (from the seed).    |
| `space_filling` | is farthest from its nearest measured point.                        |
| `uncertainty`   | the model is least sure about.                                      |
| `logei`         | has the largest expected improvement over the highest value so far. |
| `ivr` (default) | would most reduce the model's uncertainty over the whole map.       |

**Seeds and repeats.** The first 8 points of a scan are picked at random from
the seed; the method picks the rest, up to 64. Different seeds give different
starting points, so several seeds show the typical accuracy and its spread. A
repeat runs the same scan again: the answers are identical and only the timing
changes, so repeats measure timing noise. NSDF's full run uses 10 seeds and 3
repeats (30 scans per map and method); these are pilot settings.

**Metrics.**

- Accuracy: NRMSE (root-mean-square error over every point of the map, measured
  points taking their recorded values, divided by the map's max minus min),
  the same over unmeasured points only, uncertainty checks (95% coverage,
  NLPD), and whether NRMSE fell below 0.05 and 0.03.
- Speed: scans per second, step time p50/p90/p95, the server's own work per
  step, and time outside the server.
- Beam cost (estimated, for comparing methods): measurements, stage travel and
  instrument time.

## 1. Install the NSDF package and get the maps

The server needs the single `POST /v1/scan` route. It is on the
`endpoints-scan-route` branch of the NSDF repo (not yet merged into `main`):

```bash
git clone -b endpoints-scan-route https://github.com/nsdf-fabric/nsdf-mlperf-benchmark.git nsdf
cd nsdf && python3 -m venv .venv && .venv/bin/pip install -e .
source .venv/bin/activate
nsdf-benchmark download --data-root /data/nsdf
export NSDF_DATA_ROOT=/data/nsdf
```

## 2. Start the NSDF reference server

```bash
nsdf-benchmark serve --port 8000 --threads 1
```

It listens on `127.0.0.1` only, which is what `nsdf_strain.yaml` expects.

## 3. Run one map and one method

```bash
inference-endpoint benchmark from-config --config nsdf_strain.yaml
```

Results go to `report_dir` (set in `nsdf_strain.yaml`). The `nsdf/` folder holds
the NSDF results, in NSDF's own file names and layout. The other files are the
usual Endpoints report files.

```text
<report_dir>/
├── config.yaml                  # the full config the run used
├── events.jsonl                 # Endpoints event log (one line per event)
├── report.txt                   # Endpoints text report
├── sample_idx_map.json          # Endpoints sample index list
├── performance/
│   └── result_summary.json      # Endpoints speed summary (request counts, latency)
├── metrics/
│   └── final_snapshot.json      # Endpoints raw metrics at the end of the run
├── accuracy/
│   └── accuracy_results.json    # Endpoints accuracy file
└── nsdf/                        # NSDF results
    ├── result_summary.json      # main summary: speed, every scan's result, and
    │                            #   mean/median/min/max per map and method
    ├── performance.json         # scans per second, step latency p50/p90/p95,
    │                            #   planned, failed and stopped scans
    ├── accuracy_results.json    # worst and mean final NRMSE, pass/fail check
    ├── endpoint_system.json     # what the NSDF server reported about itself
    └── scans/
        └── <map>/<method>/
            └── seed<N>-repeat<M>/          # one folder per scan
                ├── events.jsonl            # one line per step: point, value,
                │                           #   errors, times, stage travel
                ├── summary.json            # the scan's final error and totals
                └── forecasts.npz           # the model's guess and uncertainty
                                            #   for every point at every step
```

With the example config (10 seeds × 3 repeats) there are 30 scan folders.

## 4. Run several maps, methods or concurrency levels

```bash
python sweep.py --config nsdf_strain.yaml --out sweep \
    --maps chess-d2-2 vulcan-d1 --methods ivr random --concurrency 1 2 4 8
```

`sweep/sweep_summary.json` merges every run. The script exits non-zero if any
scan failed.

```text
sweep/
├── sweep_summary.json           # all runs merged
├── <map>-<method>-c<N>.yaml     # config written for each run
├── <map>-<method>-c<N>.log      # console output of each run
└── <map>-<method>-c<N>/         # each run's report_dir (layout as in step 3)
```

## Notes

- For hardware comparisons keep the map, the method and `track: reference`
  fixed, and change only the system or the concurrency.
- After a run stopped with Ctrl-C, restart the NSDF server.
