# M3 multi-worker experiment sweep

This package runs the same experiment on a local multi-GPU machine or through an optional thin Modal backend.
The M3 design is 3 workloads x 4 policies at N=4 = 12 configurations, repeated 3 times = 36 timed runs.
Each N group starts workers once, resets their prefix caches before every run, and starts a fresh coordinator with its own logs and recorder.
There is no warm-up.

Temporary changes and departures from the paper are tracked in [DEVIATIONS.md](DEVIATIONS.md).

## Layout

- `plans.py`, `data/`: FEVER 500 claims, MEDEC 300 notes, ContractNLI 200 contracts joined with 17 hypotheses.
- `dataset.py`, `prepare_contract_nli.py`: deterministic subsets and offline official-data conversion.
- `config.py`, `configs/`: YAML settings and ordered N, policy, workload, rep expansion.
- `servers.py`, `runner.py`: subprocess lifecycle and host execution, with no Modal dependency.
- `results.py`: `results.csv` hand-off.
- `remote.py`, `modal_app.py`: per-N job split, results merging, and optional Modal execution.
- `tests/`: CPU tests using fixtures and fake servers, never real GPU servers.

## Own multi-GPU machine

Run commands from the repository root with Python 3.12 and `pyyaml` and `requests` installed.
Actual inference also requires this fork's vLLM dependencies, matching compiled kernels, CUDA and sufficient GPU memory.

```bash
python -m benchmark_multi_kalypso.runner --config benchmark_multi_kalypso/configs/smoke.yaml --n 2 --gpus 0,1 --out runs/smoke-001
```

For the full experiment, prepare the datasets below, set their `data_root` values in the config, and use `m3_sweep.yaml` with the desired N and exactly N GPU identifiers.
Run the command once per configured N, using a fresh output directory each time.
GPU identifiers can be CUDA indices or UUIDs; each worker receives one through `CUDA_VISIBLE_DEVICES`.
Ports 8000 and 8100 through 8100+N-1 must be free.
Workers and the coordinator bind to localhost.
Data preflight runs before worker startup and rejects undersized datasets.
SIGTERM and SIGHUP interrupt the runner so its cleanup blocks stop the server process groups.
After the first interrupt, further SIGTERM, SIGHUP and SIGINT signals are ignored until cleanup completes.
The command exits nonzero for failed runs and retains their logs and result rows.
Policies missing from Kalypso's `POLICIES` registry are not attempted and have status `skipped_policy`.
The `lmetric` policy (prefix-cache and load aware) runs from `configs/m3_lmetric.yaml`; `configs/lmetric_smoke.yaml` is a 10-row, 2-worker check.
If the workers fail to start, the command fails before writing any result rows.
Use a fresh output directory for retries because recorder files append.

Outputs include host worker logs, a config snapshot, source commit, `results.csv` and per-run request, response, coordinator log and recorder files when available.
`completion_s` measures wall time around the query POST, excluding startup, data preparation and prefix reset.
`rows_per_s` uses actual input rows, and is left empty for failed or skipped runs.
ContractNLI also records the actual hypothesis count.
Local results record the Git SHA with a `-dirty` suffix when tracked files have uncommitted changes.
The recorder can be inspected further with `vllm/kalypso/benchmark/summarize_requests.py`.

## Prepare official data offline

The included FEVER CSV contains 1000 claims extracted from `samuel/skip-inference-ci` in record ID order.
The repository's MEDEC and ContractNLI samples contain only 10 inputs, and ContractNLI has only 10 hypotheses.
Download MEDEC's 1000-note training CSV (`MEDEC-TrainingSet-1000.csv`) into `benchmark_multi_kalypso/data/medec/`.
Download `contract-nli.zip` from https://stanfordnlp.github.io/contract-nli/ and convert its `train.json` (423 contracts, 17 hypotheses).

```bash
python -m benchmark_multi_kalypso.prepare_contract_nli --input /path/to/train.json --out benchmark_multi_kalypso/data/contract_nli
```

`m3_sweep.yaml` already points MEDEC and ContractNLI at `benchmark_multi_kalypso/data/medec` and `benchmark_multi_kalypso/data/contract_nli`.
Each `data_root` is a folder with the same layout as that workload's default root.
FEVER reads `<root>/fever_claims_1000.csv`, MEDEC reads `<root>/MEDEC-TrainingSet-1000.csv`, and ContractNLI reads `<root>/contracts/` and `<root>/hypotheses/`.
Relative data roots resolve from the repository root.
ContractNLI conversion preserves all labels as integer-named hypothesis files and emits documents in source order.
Use a fresh ContractNLI output directory to avoid stale documents from earlier splits.
Place the official MEDEC CSV directly at `<root>/MEDEC-TrainingSet-1000.csv` and point `data_root` at that folder.
Kalypso reads its `Text ID`, `Text` and `Sentences` columns directly without conversion.
CSV materialization preserves headers and multiline cells; text files are selected by integer stem.
Each workload's inputs are copied once per host into `out/data/<workload>/`, with right tables in `table_<op index>` folders.
All runs reuse those copies and retain their own small `request.json` files.
Too few rows or hypotheses fail the run before any worker starts.

## Modal backend

Install the Modal SDK in your launch environment and configure your own Modal account before using this optional command.
The Modal module is syntax-checked only; no Modal execution or GPU validation was performed.

```bash
modal run benchmark_multi_kalypso/modal_app.py --config benchmark_multi_kalypso/configs/m3_sweep.yaml
# Limit to one host group when needed.
modal run benchmark_multi_kalypso/modal_app.py --config benchmark_multi_kalypso/configs/smoke.yaml --only-n 2
```

The image copies the local working tree, including configured data roots, and installs it with vLLM's standard `VLLM_USE_PRECOMPILED=1 pip install -e .`.
That install takes the compiled kernels from the pinned upstream wheel for base `2c0ee0fde8db447bd6e7d3ea0d49070661a243fa`.
The image rebuilds whenever the working tree changes.
Results record `git describe --dirty` from the launch machine.
The entrypoint spawns one container per N concurrently, requesting `A10:<N>` from `hardware.gpu_type` and `n_workers` (`A10:4` for `m3_sweep.yaml`).
Each container runs the same runner CLI used for a local host, so progress appears live in Modal logs.
Outputs are written to volume `kalypso-runs` under `<timestamp>/n<N>/`, so they survive a disconnected laptop.
When all containers finish, the entrypoint downloads them to `kalypso_modal_run/<timestamp>/` and writes the merged `results.csv` there.
If the download is interrupted, fetch it again with `modal volume get kalypso-runs <timestamp> kalypso_modal_run/<timestamp>`.
HF downloads use volume `kalypso-hf-cache` mounted at `/cache`, with `HF_HOME=/cache/hf`.
Each container has a 24-hour timeout; unusually slow groups may require a smaller matrix.

## Configuration and current limits

- `model`, `policies`, `workloads`, `n_workers`, `reps`: define the matrix; no automatic warm-up is added.
- `vllm.max_model_len`, `gpu_memory_utilization`, `extra_args`: worker settings and additional worker CLI arguments.
- `timeouts.worker_ready_s`, `coordinator_ready_s`, `query_s`: default to 1800, 120 and 3600 seconds.
- `reset_prefix_cache`: defaults true and calls every worker's `/reset_prefix_cache` outside the timer; workers always get `VLLM_SERVER_DEV_MODE=1`.
- `map_retry_max_tokens`: optional positive integer setting `KALYPSO_MAP_RETRY_MAX_TOKENS` for the coordinator's SemMap retries; null or omitted keeps Kalypso's 8192 default, and M3 uses 1024 without changing first attempts.
- `frequency_penalty`, `repetition_penalty`: optional numbers in [-2, 2] and > 0, respectively, setting `KALYPSO_FREQUENCY_PENALTY` and `KALYPSO_REPETITION_PENALTY` for the coordinator; null or omitted keeps Kalypso's defaults (0.5, 1.3), and 0.0, 1.0 disables both.
- `instrumentation.record_requests`: passes `--record-path`, so each run folder keeps `requests.jsonl`.
- `instrumentation.poll_interval`: passes coordinator `--poll-interval`; null keeps its default.
- `instrumentation.kv_cache_metrics_sample`: null omits worker KV flags; otherwise enables `--kv-cache-metrics` and sets the sample fraction after checking CLI support.

Child environments always remove `KALYPSO_COIN_FLIP_SEED` and `KALYPSO_SKIP_INFERENCE` for timed inference.
The M3 sweep defaults `kv_cache_metrics_sample` to null to avoid sampling overhead in timed runs.
Raise it to a fraction up to 1.0 for separate eviction analysis; sampling every block can perturb timing.
Workload requests never add ignored `max_tokens` arguments, and request table paths are absolute.
MEDEC and ContractNLI prompts use upstream `scenarios.py` constants.
All three workloads run pipelined; only SemAgg waits for all its input.
Full MEDEC/ContractNLI datasets and teammate policy `cost_aware` are pending inputs.
The skip-inference correctness test belongs to the separate CPU CI branch and is outside this package.

## CPU checks

```bash
PYTHONPATH=. ../main/.venv/bin/python -m pytest --noconftest benchmark_multi_kalypso/tests -q -p no:cacheprovider
python -m py_compile benchmark_multi_kalypso/modal_app.py
```

Tests never import `modal_app.py` and do not need the Modal SDK.
