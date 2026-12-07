# EC Repair Simulator

A discrete-event simulator for evaluating duplication-aware repair and placement in erasure-coded distributed storage.

## Quick start

Python 3.10 or later.

```bash
python -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
python generate_experiments_yaml.py
PYTHONHASHSEED=0 python run_experiments.py
```

For a small test: `python run_experiments.py --config smoke.yaml --output runs/smoke`.

## Configure experiments

Edit `PARAMS` and `NETWORKS` in `generate_experiments_yaml.py`, then regenerate YAML, or edit `experiments.yaml` directly. Each parameter list participates in a Cartesian product; `strategies` is a list of strategy lists. Set `environment` to `["HET1", "HET2", "HET3", "HET4"]` for heterogeneous experiments, or `["HOM"]` and `target_dup` to `[0, 0.3, 0.7]` for the homogeneous sweep.

Example network configuration in YAML:

```yaml
network:
  upload_mbps: [80, 800]
  download_ratio: [1, 2]
  pairwise_mbps: 10000
```

The file-based system builder samples upload rates uniformly, then derives each download rate by multiplying its upload rate by an independently sampled ratio. The network RNG uses the experiment seed separately from workload generation. All input rates are decimal Mbit/s; the execution model uses MiB/s. Set equal upload bounds and ratio `[1, 1]` for symmetric homogeneous networks. Optional `upload_values_mbps` supplies explicit upload rates (cycled across peers). Pairwise rates are symmetric and independent of endpoint limits.

`HOM` is 2 Gbit/s including pairwise links; `HOM10` is 10 Gbit/s. HET1–4 preserve the original upload ranges and 10 Gbit/s pairwise limit. The default failure policy `first` preserves the P0 failure experiment; `random` and `last` are available. `fixed_peer` controls stripe placement independently of failure selection. All strategies evaluate the same selected peer.

`total_mb` is original dataset size in MiB, before EC overhead. `chunk_kb` is in KiB and must currently equal 256 because the execution model uses fixed 0.25 MiB chunks. Shard capacity is `chunks_per_shard` chunks. The active builder derives shard counts from file sizes and EC parameters.

## Architecture

- `generate_experiments_yaml.py`: parameter sweeps and configuration.
- `system_builder.py`: file-based workload, placement, bandwidth generation and system state.
- `failure_manager.py`: failure selection.
- `simulation_engine.py`: strategy registry and execution.
- `repair_strategies.py`, `repair_utils.py`: repair policies and execution model.
- `experiment_manager.py`: campaign orchestration and CSV reporting.
- `run_experiments.py`: CLI only.
- `plots.py`: analysis and plotting.

## Outputs and plots

Each run writes per-experiment bandwidth CSVs, per-strategy results and an aggregated `shard.csv` to `--output` (default `Results`). Use a different output directory for each campaign to avoid overwriting previous results.

```bash
cd Results
python ../plots.py
```

The plot script supports the new network metadata and retains historical CSV grouping. Repair traffic values are MiB, repair times seconds. The old CSV field names are retained for compatibility.

## Tests

```bash
PYTHONHASHSEED=0 python -m unittest discover -s tests
```

The simulator abstracts implementation-level costs. Full thesis-scale regression and alternative strategy validation should be performed before publication.
