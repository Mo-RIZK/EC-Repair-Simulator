import os

import yaml
import random
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt

from system_b_new import SystemBuilder_n, evaluate_storage_before_repair
from simulation_engine import SimulationEngine


def read_and_label_csv(csv_path, mechanism, exp_params):
    df = pd.read_csv(csv_path)
    df["Mechanism"] = mechanism

    for key, value in exp_params.items():
        if isinstance(value, (list, tuple, dict)):
            df[key] = str(value)
        else:
            df[key] = value

    return df


def shard_cross_peer_similarity_no_zeros(
    peers,
    experiment_number=1,
    output_file="cross_peer_similarity_whisker.png",
):
    shard_list = []

    for peer in sorted(peers.keys()):
        for shard in peers[peer]:
            shard_list.append(shard)

    similarities = []
    n = len(shard_list)

    for i in range(n):
        for j in range(i + 1, n):
            s1 = shard_list[i]
            s2 = shard_list[j]

            if s1.peer == s2.peer:
                continue

            intersection = len(s1.elements & s2.elements)
            union = len(s1.elements | s2.elements)

            jaccard = (intersection / union) if union > 0 else 0

            if jaccard > 0:
                similarities.append(jaccard * 100)

    similarities = np.array(similarities)

    mean_sim = np.mean(similarities) if len(similarities) > 0 else 0
    std_sim = np.std(similarities) if len(similarities) > 0 else 0

    print("Cross-peer shard similarity statistics (zeros excluded)")
    print("Mean:", mean_sim)
    print("Standard deviation:", std_sim)
    print("Number of non-zero pairs:", len(similarities))

    plt.figure(figsize=(5, 6))

    if len(similarities) > 0:
        plt.boxplot(
            similarities,
            vert=True,
            patch_artist=True,
            showmeans=True,
            meanline=True,
            whiskerprops=dict(color="blue", linewidth=1.5),
            medianprops=dict(color="red", linewidth=1.5),
            meanprops=dict(color="green", linewidth=1.5),
        )

    plt.xticks([1], [f"Experiment {experiment_number}"])
    plt.ylabel("Similarity (%)")
    plt.xlabel("Experiment Number")
    plt.title("Variation of Cross-Peer Shard Similarities (Zeros Excluded)")
    plt.grid(True, axis="y", linestyle="--", alpha=0.7)
    plt.savefig(output_file)
    plt.close()

    return similarities, mean_sim, std_sim


def shard_cross_peer_similarity(
    peers,
    experiment_number=1,
    output_file="cross_peer_similarity_whisker.png",
):
    shard_list = []

    for peer in sorted(peers.keys()):
        for shard in peers[peer]:
            shard_list.append(shard)

    similarities = []
    n = len(shard_list)

    for i in range(n):
        for j in range(i + 1, n):
            s1 = shard_list[i]
            s2 = shard_list[j]

            if s1.peer == s2.peer:
                continue

            intersection = len(s1.elements & s2.elements)
            union = len(s1.elements | s2.elements)

            jaccard = (intersection / union) if union > 0 else 0
            similarities.append(jaccard * 100)

    similarities = np.array(similarities)

    mean_sim = np.mean(similarities) if len(similarities) > 0 else 0
    std_sim = np.std(similarities) if len(similarities) > 0 else 0

    print("Cross-peer shard similarity statistics")
    print("Mean:", mean_sim)
    print("Standard deviation:", std_sim)

    plt.figure(figsize=(5, 6))

    if len(similarities) > 0:
        plt.boxplot(
            similarities,
            vert=True,
            patch_artist=True,
            showmeans=True,
            meanline=True,
            whiskerprops=dict(color="blue", linewidth=1.5),
            medianprops=dict(color="red", linewidth=1.5),
            meanprops=dict(color="green", linewidth=1.5),
        )

    plt.xticks([1], [f"Experiment {experiment_number}"])
    plt.ylabel("Similarity (%)")
    plt.xlabel("Experiment Number")
    plt.title("Variation of Cross-Peer Shard Similarities (Whisker Plot)")
    plt.grid(True, axis="y", linestyle="--", alpha=0.7)
    plt.savefig(output_file)
    plt.close()

    return similarities, mean_sim, std_sim


if __name__ == "__main__":
    with open("experiments.yaml", "r") as f:
        config = yaml.safe_load(f)

    experiments = config["experiments"]
    aggregated_dfs = []

    engine = SimulationEngine()

    mechanism_map = {
        "Balanced": "balanced.csv",
        "SIM_Aware_System": "SIM-system.csv",
        "SIM_WithoutLoad" : "SIM-without-load.csv",
        "MaxMinMFS": "max-min-mfs.csv",
        "BAL_F": "BAL_F.csv",
        "SIM_F": "SIM_F.csv",
        "SIM_NL_F": "SIM_NL_F.csv",
        "MaxMin_F": "MaxMin_F.csv",
        "MaxMinRepairStrategy": "Max-Min.csv",
    }

    mechanism_label_map = {
        "Balanced": "Balanced",
        "SIM_Aware_System": "SIM-Aware",
        "SIM_WithoutLoad": "SIM_WithoutLoad",
        "MaxMinMFS": "Max-Min-MFS",
        "BAL_F": "BAL_F",
        "SIM_F": "SIM_F",
        "MaxMin_F": "MaxMin_F",
        "SIM_NL_F": "SIM_NL_F",
        "MaxMinRepairStrategy": "Max-Min",
    }

    for exp in experiments:
        name = exp["name"]

        print(f"\nexperiment {name}")

        seed = exp.get("seed", 10)

        num_peers = exp["num_peers"]
        chunks_per_shard = exp["chunks_per_shard"]
        target_dup = exp["target_dup"]

        n = exp["n"]
        k = exp["k"]

        min_bw = exp["min_bandwidth"]
        max_bw = exp["max_bandwidth"]

        min_peer_incoming_bandwidth = exp.get(
            "min_peer_incoming_bandwidth",
            100,
        )

        max_peer_incoming_bandwidth = exp.get(
            "max_peer_incoming_bandwidth",
            100,
        )

        min_peer_outgoing_bandwidth = exp.get(
            "min_peer_outgoing_bandwidth",
            50,
        )

        max_peer_outgoing_bandwidth = exp.get(
            "max_peer_outgoing_bandwidth",
            50,
        )

        file_count = exp.get("file_count", 100)
        size_variation = exp.get("size_variation", 0)
        total_mb = exp.get("total_mb", 140000)
        chunk_kb = exp.get("chunk_kb", 256)

        print(f"=== Running experiment: {name} with seed {seed} ===")
        print(
            "Generation parameters: "
            f"file_count={file_count}, "
            f"size_variation={size_variation}, "
            f"total_mb={total_mb}, "
            f"chunk_kb={chunk_kb}"
        )

        random.seed(seed)
        GLOBAL_IN_LIST_MBPS = [
            728 / 8,
            1152 / 8,
            100 / 8,
            312 / 8,
            1256 / 8,
            1048 / 8,
            80 / 8,
            976 / 8,
            1384 / 8,
            120 / 8,
        ]

        GLOBAL_IN_LIST_MBPS_init = [
            10240 / 8,
        ]

        GLOBAL_OUT_MBPS = [10240 / 8]

        PAIRWISE_LIMITS_MBPS = [10240 / 8]

        builder = SystemBuilder_n(
            num_peers=num_peers,
            chunks_per_shard=chunks_per_shard,
            target_dup=target_dup,
            min_bandwidth=min_bw,
            max_bandwidth=max_bw,
            min_peer_incoming_bandwidth=min_peer_incoming_bandwidth,
            max_peer_incoming_bandwidth=max_peer_incoming_bandwidth,
            min_peer_outgoing_bandwidth=min_peer_outgoing_bandwidth,
            max_peer_outgoing_bandwidth=max_peer_outgoing_bandwidth,
            seed=seed,
            file_count=file_count,
            size_variation=size_variation,
            total_mb=total_mb,
            chunk_kb=chunk_kb,

            manual_incoming_bandwidths=GLOBAL_IN_LIST_MBPS,
            manual_outgoing_bandwidths=GLOBAL_OUT_MBPS,
            manual_pairwise_bandwidths=PAIRWISE_LIMITS_MBPS,
        )

        state = builder.build(n=n, k=k)

        for peer in sorted(state.peers.keys()):
            print(f"{peer}: {len(state.peers[peer])} shards")

        storage_before = evaluate_storage_before_repair(
            state=state,
            chunk_kb=chunk_kb,
        )

        print("Storage before repair (MB):", storage_before["total_storage_mb"])

        csv_base = f"{name}_"

        for internal_name, suffix in mechanism_map.items():
            csv_path = csv_base + suffix

            results = engine.run_all_failures(
                state=state,
                repair_model_name=internal_name,
                n=n,
                k=k,
            )

            engine.write_results_to_csv(results, csv_path)

            aggregated_dfs.append(
                read_and_label_csv(
                    csv_path=csv_path,
                    mechanism=mechanism_label_map[internal_name],
                    exp_params=exp,
                )
            )

        print(f"=== Finished experiment: {name} ===")

    final_df = pd.concat(aggregated_dfs, ignore_index=True)
    final_df.to_csv("shard.csv", index=False)

    print("\n=== Aggregated results saved to shard.csv ===")