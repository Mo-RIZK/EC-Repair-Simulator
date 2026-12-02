# EC Repair Simulator

A Python-based, discrete-event simulator for evaluating retrieval, repair scheduling and repaired-data placement in erasure-coded distributed storage systems with data duplication and heterogeneous network resources.

## About the project

This simulator was developed to study how distributed storage systems recover data after a storage peer fails. In particular, it explores whether existing copies of chunks can be reused during repair, how network heterogeneity affects recovery, and where repaired data should be placed.

The retrieval model is inspired by ECWDI, introduced in ALTOCUMULUS. On top of this model, the simulator implements several repair and placement strategies that exploit data duplication and distribute repair work across available peers. The same generated storage environment can be used to compare these strategies.

The simulator is written in Python. It works with synthetic chunk identifiers and simulated network transfers, so experiments do not require an IPFS cluster or physical storage nodes. It does not perform actual erasure coding on file contents.


## Contents

- [Simulation model](#simulation-model)
- [Repair strategies](#repair-strategies)
- [Repository structure](#repository-structure)
- [Installation](#installation)
- [Quick start](#quick-start)
- [Experiment configuration](#experiment-configuration)
- [Network configuration](#network-configuration)
- [Results and visualization](#results-and-visualization)
- [Extending the simulator](#extending-the-simulator)
- [Reproducibility and limitations](#reproducibility-and-limitations)

## Simulation model

An experiment starts with a generated storage system, fails a peer, and then runs each repair strategy against the initial state. The following diagram shows the main steps.

```mermaid
flowchart TD
    A[Experiment configuration] --> B[Synthetic files and duplicated chunks]
    B --> C[Shard and stripe placement]
    C --> D[Peer and link bandwidth assignment]
    D --> E[Single peer failure]
    E --> F[Repair and destination scheduling]
    F --> G[Chunk recovery plans]
    G --> H[Event-driven network simulation]
    H --> I[Repair and relocation completion]
    I --> J[CSV metrics and plots]
```

### Generating the storage system

The first step in an experiment is to generate a storage system. `SystemBuilder_n` creates files represented by sequences of synthetic chunk identifiers. The total number of logical chunk positions is calculated as `total_mb * 1024 // chunk_kb`. The number of distinct identifiers is `int(total_chunks * (1 - target_dup))`. After assigning the distinct identifiers, the generator fills the remaining positions by sampling existing identifiers. Consequently, the target duplication ratio describes the logical workload, not necessarily the observed cross-peer duplication or physical storage savings.

Files are divided into stripes containing `n + k` shards, where `n` is the number of contributions required for reconstruction and `k` is the redundancy parameter. Each shard is assigned to a distinct peer within its stripe. Shard capacity is bounded by `chunks_per_shard`; final partial stripes use smaller equal-capacity shards and padding identifiers where necessary.

The active builder includes a fixed peer (`P0` by default) in every stripe and rotates the remaining placements across other peers. This deliberately creates a workload in which the failure of P0 affects every stripe. It is not a uniform random placement model. Chunk identifiers are stored in sets at shard and peer level, allowing duplicate identifiers to be counted once within those sets.

The generated state includes peer-to-shard assignments, peer-to-chunk and chunk-to-peer indexes, stripe membership, pairwise bandwidths, and peer incoming and outgoing bandwidths. See [`system_b_new.py`](system_b_new.py) and [`models.py`](models.py).

### Failure model

The experiment runner simulates the failure of the first lexicographically sorted peer (normally P0) and invokes each configured repair strategy on the same initial storage state. The failed peer is excluded from recovery sources and destinations. The strategies attempt to recover its unavailable shards while maintaining stripe-level placement constraints. The engine also exposes `run_single_failure()` for selecting another failed peer programmatically.

### ECWDI-inspired retrieval

When a chunk needs to be reconstructed, the simulator uses a simplified version of the ECWDI retrieval idea from ALTOCUMULUS. Here, a repair peer selects up to `n` available stripe members, ranking remote helpers by the minimum of:

- the helper-to-repair-peer link bandwidth;
- the helper's outgoing bandwidth;
- the repair peer's incoming bandwidth.

A local stripe contribution is prioritized and requires no network transfer. Ties between remote helpers are resolved by peer identifier. When reconstruction is required, the selected remote helpers transmit their contributions concurrently; the chunk becomes available when all required transfers complete.

The distinction from the original ECWDI mechanism is worth noting. Helper selection occurs during plan construction; the simulator does not issue additional speculative requests in response to slow transfers or cancel redundant requests after the first `n` responses.

### Duplication-aware recovery

Depending on the selected repair strategy, a missing shard is recovered using three categories of chunks:

| Category | Recovery operation | Incoming traffic per chunk |
| --- | --- | --- |
| Local (L) | Reuse an identifier already present at the repair peer | 0 |
| Direct (D) | Retrieve an existing copy from another surviving peer | q |
| Missing (M) | Retrieve EC contributions from surviving stripe members | n × q, or (n − 1) × q with a local stripe contribution |

Here `q` is the simulated chunk size (currently 0.25 MB). For a repair peer with no local stripe contribution, the modeled incoming volume is `q × (D + n × M)`. With a local stripe contribution it is `q × (D + (n − 1) × M)`.

Balanced variants exploit local overlap but do not perform direct remote duplicate retrieval. Similarity-aware and Max-Min variants also consider remote copies. Source selection policies differ between strategies. The simulator represents reconstruction as a set of required communication flows, not a computation over encoded bytes.

### Heterogeneous bandwidth and dynamic contention

Each peer has independent incoming and outgoing bandwidth capacities, and each peer pair has a link bandwidth. For an active transfer from peer i to peer j, the instantaneous rate is modeled as:

```text
rate(i,j,t) = min(link(i,j), outgoing(i)/out_flows(i,t), incoming(j)/in_flows(j,t))
```

The flow counts include active background transfers when provided. The event-driven engine updates the remaining transfer volumes and recomputes rates as flows start or finish. It advances simulated time between events instead of using wall-clock sleeps. This captures competition for upload and download resources across concurrent repair and relocation operations. It is a simplified equal-share model, not a packet-level or globally optimized bandwidth allocator.

### Parallel repair and pipelined relocation

The repair peer performs recovery, while the destination peer stores the repaired shard. If the repair peer already holds a shard from the same stripe, the strategies select a different eligible destination. Destination selection excludes the failed peer and peers already holding a shard from that stripe.

All scheduled shard jobs begin at simulated time zero. Within each job, chunk recovery is sequential, but the contributions for an individual EC reconstruction run concurrently. A recovered chunk can be sent to its destination immediately, overlapping its transmission with recovery of the next chunk. Different shard jobs and their send flows can also overlap.

```text
Recovery:   [chunk 1][chunk 2][chunk 3]
Relocation:          [chunk 1][chunk 2][chunk 3]
```

The illustration assumes equal durations; actual durations depend on contention. Job completion includes required relocation transfers. The overall repair makespan is the latest completion among scheduled jobs.

See [`repair_utils.py`](repair_utils.py), particularly `build_chunk_repair_plans()` and `simulate_parallel_shard_jobs()`.

## Repair strategies

There are nine repair strategies in the current implementation. They differ mainly in how they choose a repair peer and, when needed, a destination for the recovered shard. The table below gives the names used in the code and the corresponding output files.

| Engine identifier | Repair peer selection | Relocation policy | CSV suffix |
| --- | --- | --- | --- |
| `Balanced` | Minimum assigned shard count; random tie-break | Most free space | `balanced.csv` |
| `SIM_Aware_System` | Local similarity, then repair load | Most free space | `SIM-system.csv` |
| `SIM_WithoutLoad` | Local similarity without load balancing | Most free space | `SIM-without-load.csv` |
| `MaxMinMFS` | Global Max-Min using estimated incoming load | Most free space | `max-min-mfs.csv` |
| `BAL_F` | Balanced | Fixed fastest destination order | `BAL_F.csv` |
| `SIM_F` | Similarity and load | Fixed fastest destination order | `SIM_F.csv` |
| `SIM_NL_F` | Similarity without load balancing | Fixed fastest destination order | `SIM_NL_F.csv` |
| `MaxMin_F` | Global Max-Min | Fixed fastest destination order | `MaxMin_F.csv` |
| `MaxMinRepairStrategy` | Global relocation-aware Max-Min | Estimated incoming completion time | `Max-Min.csv` |

Most-free-space selection uses the smallest tracked unique-chunk storage footprint among eligible peers, rather than a configured physical disk capacity. Fixed-fastest selection ranks peers by incoming bandwidth once, then selects the first valid destination. These relocation policies apply when relocation is necessary.

The global Max-Min approaches precompute candidate recovery costs, estimate completion using accumulated incoming load and choose the shard with the largest best estimated completion time at each scheduling step. The relocation-aware variant considers the maximum of estimated repair and destination incoming times when relocation is required. Scheduling estimates are incoming-bandwidth based; actual simulated execution additionally accounts for outgoing bandwidth and pairwise links. In other words, upload contention affects simulated execution, but is not explicitly included in these scheduling estimates.

The strategy implementations are in [`repair_strategies.py`](repair_strategies.py); the registry is in [`simulation_engine.py`](simulation_engine.py).

## Repository structure

```text
EC Repair Simulator/
├── README.md
├── experiments.yaml              # Experiment definitions
├── generate_experiments_yaml.py  # Generate parameter combinations
├── run_experiments.py            # Main experiment runner
├── system_b_new.py               # Active synthetic workload and storage builder
├── system_builder.py             # Alternative builder
├── models.py                     # Shard, SystemState and RepairResult
├── repair_strategies.py          # Repair and placement policies
├── repair_utils.py               # Recovery plans and discrete-event flow engine
├── simulation_engine.py          # Strategy dispatch and CSV serialization
├── failure_manager.py            # Additional failure utilities
├── plots.py                      # CSV-based visualization
└── shard.csv                     # Aggregated results (generated/previous results)
```

## Installation

Use Python 3.10 or later (the source uses modern union type annotations). Python 3.12 is a suitable choice.

```bash
git clone https://gitlab.inria.fr/damas/similarity-aware-repair.git
cd similarity-aware-repair
python3 -m venv .venv
source .venv/bin/activate
python -m pip install --upgrade pip
python -m pip install numpy pandas matplotlib seaborn pyyaml
```

If you prefer GitHub, use `git clone https://github.com/Mo-RIZK/EC-Repair-Simulator.git` and `cd EC-Repair-Simulator` instead.

On Windows PowerShell, create and activate the environment using:

```powershell
py -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install numpy pandas matplotlib seaborn pyyaml
```

The current repository does not provide a pinned dependency manifest. No external storage cluster, Docker installation, or network emulator is required.

## Quick start

Run commands from the repository root. Back up `experiments.yaml` and any existing `shard.csv` or experiment CSVs before running, because the scripts overwrite files with matching names.

For a small initial experiment, replace the contents of `experiments.yaml` with:

```yaml
experiments:
- name: smoke
  seed: 10
  num_peers: 8
  num_shards: 5000
  chunks_per_shard: 8
  file_count: 2
  size_variation: 0.0
  total_mb: 8
  chunk_kb: 256
  target_dup: 0.3
  num_tiers: 2
  n: 4
  k: 2
  min_bandwidth: 100
  max_bandwidth: 100
  min_peer_incoming_bandwidth: 10
  max_peer_incoming_bandwidth: 100
  min_peer_outgoing_bandwidth: 100
  max_peer_outgoing_bandwidth: 100
```

The legacy `num_shards` and `num_tiers` fields are included for compatibility with the plotting script; they do not control the active builder. The manual bandwidth lists in the runner override the YAML bandwidth ranges (see below).

Execute all nine strategies:

```bash
python run_experiments.py
```

For headless Linux environments, use `MPLBACKEND=Agg python run_experiments.py` if needed. The runner prints peer shard counts, storage statistics and strategy progress. It writes nine per-strategy CSV files for the experiment and aggregates them into `shard.csv`.

Generate figures:

```bash
python plots.py
```

The example is intended as a quick check of all nine strategies and the plotting script. Expect nine strategy CSVs and an aggregate CSV, followed by figures when running the plotting script. A single configuration is useful for checking execution; meaningful trend plots require a parameter sweep.

## Experiment configuration

`experiments.yaml` contains an `experiments` list. Add another mapping to run another scenario, using a distinct `name` for each one.

| Field | Meaning |
| --- | --- |
| `name` | Experiment identifier and output filename prefix |
| `seed` | Random seed (default 10) |
| `num_peers` | Number of storage peers |
| `chunks_per_shard` | Maximum logical chunk positions per shard |
| `file_count` | Number of synthetic files (default 100) |
| `size_variation` | File-size variation parameter (default 0) |
| `total_mb` | Logical workload size in MB (default 140000) |
| `chunk_kb` | Builder chunk size in KB (default 256); repair size is separately fixed |
| `target_dup` | Target logical duplication fraction in [0, 1) |
| `n`, `k` | EC reconstruction threshold and redundancy |
| `min_bandwidth`, `max_bandwidth` | Pairwise bandwidth range |
| `min_peer_incoming_bandwidth`, `max_peer_incoming_bandwidth` | Incoming bandwidth range (defaults 100, 100) |
| `min_peer_outgoing_bandwidth`, `max_peer_outgoing_bandwidth` | Outgoing bandwidth range (defaults 50, 50) |

Bandwidth ranges are effective only when the corresponding manual lists are not supplied. Rates used by the transfer engine are in MB/s. `num_shards`, `num_tiers`, `replication_tiers` and `min_chunks_per_shard` may appear in generated configurations but are not consumed by the active runner for workload generation. The actual shard count follows from file sizes, stripe width and shard capacity. Keep `num_shards` and `num_tiers` in YAML when using the existing plotting driver.

Use positive workload sizes and bandwidths, `n >= 1`, `k >= 1` for single-failure EC recovery, and preferably `num_peers > n + k` to ensure a spare destination exists outside a stripe. The builder accepts `n + k <= num_peers`, but equality can prevent valid replacement placement. Keep `chunk_kb: 256` for consistency with the repair engine. Ensure enough logical chunks exist for the requested file count and at least one distinct chunk identifier remains.

### Generating parameter sweeps

Edit the `params` dictionary and associated tier-generation settings in `generate_experiments_yaml.py`, then run:

```bash
python generate_experiments_yaml.py
python run_experiments.py
python plots.py
```

The generator builds parameter combinations, applies its validation rules, and overwrites `experiments.yaml`. Its tier-generation metadata belongs to the configuration generator; the active builder uses `target_dup` and does not apply the generated replication tiers. For a duplication sweep, vary `target_dup` while holding other effective settings constant. For a peer-count or EC sweep, vary `num_peers` or `n` and `k` while retaining feasible stripe placement.

## Network configuration

The current runner passes three explicit bandwidth lists to `SystemBuilder_n`:

- `GLOBAL_IN_LIST_MBPS`: `[91, 144, 12.5, 39, 157, 131, 10, 122, 173, 15]` MB/s.
- `GLOBAL_OUT_MBPS`: `[1280]` MB/s.
- `PAIRWISE_LIMITS_MBPS`: `[1280]` MB/s.

The lists are repeated cyclically as peers or links are assigned. The variable names contain `MBPS`, but the values passed to the simulator are MB/s; the original numeric inputs are divided by eight in the runner.

To test another heterogeneous environment, edit these lists in `run_experiments.py`. For a homogeneous environment, use singleton lists such as `[100]` for each capacity. To use the YAML ranges instead, set the corresponding `manual_incoming_bandwidths`, `manual_outgoing_bandwidths` or `manual_pairwise_bandwidths` arguments to `None` in the builder call. Merely changing YAML bandwidth fields does not change the default manual bandwidth assignment.

## Results and visualization

After an experiment, you can inspect the CSV files directly or use the supplied plotting script. For most comparisons, start with the total repair time and overall repair traffic, then look at the storage and helper statistics to understand why the strategies differ.

Each experiment produces `<name>_<suffix>` CSV files as listed in the strategy table. `shard.csv` combines the strategy results and adds `Mechanism` and the experiment configuration fields. For example, `Balanced` is labeled `Balanced`, `SIM_Aware_System` is labeled `SIM-Aware`, `MaxMinMFS` is labeled `Max-Min-MFS`, and `MaxMinRepairStrategy` is labeled `Max-Min` in newly generated aggregate results.

| CSV column | Interpretation |
| --- | --- |
| `Repair Peer` | Failed peer identifier (despite the column name) |
| `Total Repair Time` | Simulated repair makespan, seconds |
| `Overall repair traffic` | Overall modeled network traffic, MB |
| `Overall traffic IN` | Recovery traffic into repair peers, MB |
| `Overall traffic OUT` | Relocation traffic, MB |
| `Min repairing peer traffic`, `Max repairing peer traffic` | Minimum positive and maximum attributed target traffic, MB |
| `Avoided Repair Traffic` | Strategy-reported reuse/savings counter, MB; not necessarily baseline traffic minus actual traffic |
| `Storage Before Repair`, `Storage After Repair` | Modeled unique-chunk storage footprint, MB |
| `Storage Saved After Repair` | Before minus after storage footprint, MB; can be negative |
| `Max contributor: count`, `Min contributor: count` | Helper identifier and contribution count |
| `Total Max Helper Traffic`, `Total Min Helper Traffic` | Extremal helper traffic totals, MB |
| `Download Time`, `Send Time` | Comma-separated per-shard phase times, seconds |
| `Peer Storage Before`, `Peer Storage After` | Comma-separated unique-chunk counts in sorted peer order; failed peer omitted after repair |

The download and send phases can overlap; do not sum their durations to derive the makespan. Use `Total Repair Time` for end-to-end comparisons. Some strategies calculate traffic or savings counters differently, so inspect their accounting before interpreting cross-strategy savings as an exact baseline difference.

`plots.py` reads `shard.csv` and creates configuration-specific directories beginning with `Figures_shard_` or `Figures_shard_num_peers_`. It includes per-configuration plots and comparisons of repair time and storage savings against duplication ratio and peer count. Existing aggregate CSVs may originate from older versions with different strategy labels; regenerate results before comparing current strategies. Check plotting unit conversions against the CSV definitions before using figures in publications.

## Extending the simulator

### Run a selected strategy programmatically

Inside the experiment loop in `run_experiments.py`, after `state = builder.build(n=n, k=k)`, the following code can be used to execute a single strategy:

```python
engine = SimulationEngine()
result = engine.run_single_failure(
    state=state,
    failed_peer="P0",
    repair_model_name="MaxMinRepairStrategy",
    n=n,
    k=k,
)
print(result.total_repair_time)
engine.write_results_to_csv([result], "custom_result.csv")
```

Alternatively, restrict `mechanism_map` in the runner to the strategies to execute, retaining matching entries in `mechanism_label_map`.

### Add a repair strategy

1. Implement a subclass of `RepairStrategy` in `repair_strategies.py` with the `run(state, failed_peer, n, k)` interface returning a `RepairResult`.
2. Select repair peers, direct sources, eligible EC helpers and valid destination peers.
3. Construct chunk plans using `build_chunk_repair_plans()` and wrap them in `ShardRepairJob` objects.
4. Execute the jobs with `simulate_parallel_shard_jobs()` and compute the relevant repair metrics.
5. Register the strategy in `SimulationEngine.strategies` and add its filename and display label to the runner maps.
6. Validate the strategy on a small workload before running a large sweep.

## Reproducibility and limitations

- The runner seeds Python's random generator and reuses a generated initial state across strategies. Random tie-breaking and set iteration can affect repeatability; record the source revision, Python version, dependency versions, seed and effective bandwidth lists. For stricter repeatability, set `PYTHONHASHSEED` before launching Python and consider independently reseeding each strategy in a controlled evaluation.
- Only one peer failure is executed by default. `run_all_failures()` currently slices the sorted peer list to its first element. It does not simulate simultaneous failures, churn or repeated repair rounds.
- The active workload builder uses a fixed peer in every stripe, synthetic identifiers and sets rather than actual encoded data. It does not separately generate physical parity payloads or account for CPU decoding, disk I/O or protocol overhead.
- The ECWDI abstraction uses static helper ranking, not adaptive timer-driven speculative retrieval.
- The network model is flow-level, with equal sharing at each endpoint and per-flow link limits. It does not model RTT, packet loss, congestion-control protocols or shared-link aggregate capacity.
- `CHUNK_MB = 0.25` in `repair_utils.py` is fixed independently of YAML `chunk_kb`. Keep the latter at 256 unless the implementation is updated consistently.
- The default runner's manual bandwidths override the YAML ranges; some legacy YAML fields are metadata only.
- Strategies may skip infeasible shards or stop when no feasible assignment remains. The current CSV does not report an explicit repaired-shard count or success fraction. Verify full recovery before interpreting a low makespan as superior performance.
- Storage is represented by unique identifier counts, not a physical storage-capacity model. Padding and duplicate treatment should be checked when comparing logical and physical sizes.
- Large workloads can be expensive in memory and runtime, especially for global candidate scheduling and concurrent flow simulation. Begin with a small experiment.

## Research context and citation

The simulator is motivated by ALTOCUMULUS's ECWDI retrieval strategy and supports research into duplication-aware repair, heterogeneous resource utilization and repaired-data placement. When using the simulator in research, cite the relevant ALTOCUMULUS publication and the exact simulator revision used in the evaluation. A formal bibliographic citation is not included here because publication metadata has not been supplied in the repository.

The primary implementation references are the source files linked throughout this README. The project is available on [Inria GitLab](https://gitlab.inria.fr/damas/similarity-aware-repair) and [GitHub](https://github.com/Mo-RIZK/EC-Repair-Simulator).

## License and contributions

No explicit license file is present in the supplied repository snapshot. Consult the repository maintainers before redistributing or reusing the code outside its authorized scope. Report reproducible issues with the experiment YAML, effective bandwidth configuration, source revision and relevant output or traceback through the repository's issue tracker, subject to project access permissions.
