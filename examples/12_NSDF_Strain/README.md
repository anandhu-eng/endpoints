# NSDF recorded-strain benchmark

Runs the NSDF strain-map benchmark
([nsdf-fabric/nsdf-mlperf-benchmark](https://github.com/nsdf-fabric/nsdf-mlperf-benchmark))
with the Endpoints client. See [docs/nsdf/DESIGN.md](../../docs/nsdf/DESIGN.md)
for how it works.

## 1. Get the maps

In an environment with the NSDF package installed:

```bash
nsdf-benchmark download --data-root /data/nsdf
export NSDF_DATA_ROOT=/data/nsdf
```

## 2. Start the NSDF reference server

```bash
nsdf-benchmark serve --port 8000 --threads 1
```

The server must have the single `POST /v1/scan` route.

## 3. Run one map and one method

```bash
inference-endpoint benchmark from-config --config nsdf_strain.yaml
```

Results are in `<report_dir>/nsdf/` (NSDF file names) and the usual Endpoints
report files.

## 4. Run several maps, methods or concurrency levels

```bash
python sweep.py --config nsdf_strain.yaml --out sweep \
    --maps chess-d2-2 vulcan-d1 --methods ivr random --concurrency 1 2 4 8
```

`sweep/sweep_summary.json` merges every run. The script exits non-zero if any
scan failed.

## Notes

- For hardware comparisons keep the map, the method and `track: reference`
  fixed, and change only the system or the concurrency.
- After a run stopped with Ctrl-C, restart the NSDF server.
