"""Coordinate configured experiments and persist their measurements."""
from pathlib import Path
import random
import pandas as pd
import yaml

from failure_manager import FailureManager
from simulation_engine import SimulationEngine
from system_builder import SystemBuilder

SUFFIXES = {"Balanced": "balanced", "SIM_WithoutLoad": "SIM-without-load"}


def run_campaign(config_path, output_dir):
    with open(config_path) as stream:
        experiments = yaml.safe_load(stream)["experiments"]
    output = Path(output_dir)
    output.mkdir(parents=True, exist_ok=True)
    engine = SimulationEngine()
    frames = []
    for exp in experiments:
        if exp["chunk_kb"] != 256:
            raise ValueError("The repair execution model requires 256 KiB chunks")
        name = exp["name"]
        if Path(name).name != name or name in (".", ".."):
            raise ValueError("Experiment name must be a simple filename")
        builder = SystemBuilder.from_config(exp)
        state = builder.build(exp["n"], exp["k"],
                              fixed_peer=exp.get("fixed_peer", "P0"),
                              shuffle_allocs=exp.get("shuffle_allocs", True))
        random.seed(exp["seed"])
        failed = FailureManager(exp.get("failure_strategy", "first")).select_failed_peer(
            sorted(state.peers))
        factor = 8 * 1024**2 / 1_000_000
        bandwidths = pd.DataFrame([
            {"Peer": peer, "Upload (Mbps)": state.outgoing_bandwidths[peer] * factor,
             "Download (Mbps)": state.incoming_bandwidths[peer] * factor}
            for peer in sorted(state.peers, key=lambda p: int(p[1:]))
        ])
        bandwidths.to_csv(output / f"{name}_bandwidths.csv", index=False)
        for strategy in exp["strategies"]:
            print(f"{name}: {strategy}, failed peer {failed}")
            result = engine.run_single_failure(state, failed, strategy, exp["n"], exp["k"])
            path = output / f"{name}_{SUFFIXES.get(strategy, strategy)}.csv"
            engine.write_results_to_csv([result], path)
            frame = pd.read_csv(path)
            frame["Mechanism"] = strategy
            frame["Environment"] = exp["environment"]
            for key, value in exp.items():
                frame[key] = str(value) if isinstance(value, (list, dict, tuple)) else value
            frame["num_shards"] = sum(len(shards) for shards in state.peers.values())
            frame["failed_shard_capacity_mib"] = sum(
                shard.capacity for shard in state.peers[failed]) * exp["chunk_kb"] / 1024
            frames.append(frame)
    if frames:
        pd.concat(frames, ignore_index=True).to_csv(output / "shard.csv", index=False)
