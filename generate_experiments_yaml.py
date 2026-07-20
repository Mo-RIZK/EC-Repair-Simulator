import itertools
import yaml
import copy
import math
import random
import numpy as np
from collections import defaultdict


class FlowList(list):
    pass


def flow_list_representer(dumper, data):
    return dumper.represent_sequence(
        "tag:yaml.org,2002:seq",
        data,
        flow_style=True
    )


yaml.add_representer(FlowList, flow_list_representer)


params = {
    "seed": [10],

    "num_peers": [26],
    "num_shards": [5000],
    "chunks_per_shard": [400],

    "file_count": [100],
    "size_variation": [0.9],
    "total_mb": [50000],
    "chunk_kb": [256],

    "target_dup": [0.7],
    "tier_rep_range": [[1, 2]],
    "num_tiers": [2],
    "nk": [(10, 4)],

    "min_bandwidth": [500000],
    "max_bandwidth": [500000],

    "min_peer_incoming_bandwidth": [2],
    "max_peer_incoming_bandwidth": [1700],

    "min_peer_outgoing_bandwidth": [1000000],
    "max_peer_outgoing_bandwidth": [1000000],

    "min_chunks_per_shard": [10],
}


def generate_replication_tiers_zipf(
    total_dup_slots,
    tier_rep_range,
    seed,
    num_tiers=5,
    zipf_exponent=2.0,
    skew_replication=True,
):
    if total_dup_slots <= 0:
        return []

    if num_tiers <= 0:
        raise ValueError("num_tiers must be > 0")

    if zipf_exponent <= 1.0:
        raise ValueError("zipf_exponent must be > 1.0 for np.random.zipf")

    min_rep, max_rep = tier_rep_range

    if min_rep <= 0 or max_rep <= 0:
        raise ValueError("replication factors must be > 0")

    if min_rep > max_rep:
        raise ValueError("tier_rep_range must satisfy min_rep <= max_rep")

    np.random.seed(seed)
    random.seed(seed)

    sample_size = max(1000, num_tiers * 200)
    zipf_samples = np.random.zipf(a=zipf_exponent, size=sample_size)

    clipped = np.clip(zipf_samples, 1, num_tiers)

    counts = np.zeros(num_tiers, dtype=int)
    for x in clipped:
        counts[x - 1] += 1

    if counts.sum() == 0:
        counts[:] = 1

    weights = counts / counts.sum()

    raw_slots = weights * total_dup_slots
    tier_slots = np.floor(raw_slots).astype(int)
    remainder = total_dup_slots - int(tier_slots.sum())

    fractional_parts = raw_slots - tier_slots
    order = np.argsort(-fractional_parts)

    for j in range(remainder):
        tier_slots[order[j % num_tiers]] += 1

    if skew_replication:
        tier_order_by_mass = np.argsort(-tier_slots)

        if num_tiers == 1:
            rep_values_sorted = [max_rep]
        else:
            rep_values_sorted = np.linspace(max_rep, min_rep, num=num_tiers)
            rep_values_sorted = np.rint(rep_values_sorted).astype(int).tolist()

        rep_list = [min_rep] * num_tiers

        for rank_idx, tier_idx in enumerate(tier_order_by_mass):
            rep_list[tier_idx] = max(
                min_rep,
                min(rep_values_sorted[rank_idx], max_rep)
            )
    else:
        rep_list = [random.randint(min_rep, max_rep) for _ in range(num_tiers)]

    replication_tiers = [
        [float(tier_slots[i]) / float(total_dup_slots), int(rep_list[i])]
        for i in range(num_tiers)
        if tier_slots[i] > 0
    ]

    total_perc = sum(p[0] for p in replication_tiers)

    if replication_tiers and abs(total_perc - 1.0) > 1e-12:
        replication_tiers[-1][0] += 1.0 - total_perc

    return replication_tiers


def aggregate_replication_tiers(replication_tiers):
    agg = defaultdict(float)

    for perc, rep in replication_tiers:
        agg[rep] += perc

    aggregated = [
        [round(agg[rep], 6), rep]
        for rep in sorted(agg.keys(), reverse=True)
    ]

    total = sum(p[0] for p in aggregated)

    if aggregated and abs(total - 1.0) > 1e-12:
        aggregated[-1][0] += 1.0 - total

    return aggregated


def validate_experiment(exp):
    num_peers = exp["num_peers"]
    replication_tiers = exp["replication_tiers"]

    total_slots = exp["num_shards"] * exp["chunks_per_shard"]
    allowed_dup_slots = int(total_slots * exp["target_dup"])

    max_copies = 1

    if exp["target_dup"] != 0.0:
        for perc, rep in replication_tiers:
            tier_slots = int(allowed_dup_slots * perc)

            if tier_slots <= 0:
                continue

            num_elements = max(1, math.ceil(tier_slots / rep))
            max_copies_in_tier = math.ceil(tier_slots / num_elements)
            max_copies = max(max_copies, max_copies_in_tier)

        if max_copies > num_peers:
            raise ValueError(
                f"max copies per element ({max_copies}) exceed number of peers ({num_peers})"
            )

    stripe_size = exp["n"] + exp["k"]

    if stripe_size > num_peers:
        raise ValueError(
            f"n+k ({stripe_size}) exceeds number of peers ({num_peers})"
        )

    if exp["file_count"] <= 0:
        raise ValueError("file_count must be > 0")

    if exp["size_variation"] < 0:
        raise ValueError("size_variation must be >= 0")

    if exp["total_mb"] <= 0:
        raise ValueError("total_mb must be > 0")

    if exp["chunk_kb"] <= 0:
        raise ValueError("chunk_kb must be > 0")

    total_chunks = (exp["total_mb"] * 1024) // exp["chunk_kb"]

    if total_chunks <= 0:
        raise ValueError("total_mb/chunk_kb produces zero chunks")

    if total_chunks < exp["file_count"]:
        raise ValueError("total_chunks must be >= file_count")

    if exp["min_bandwidth"] <= 0 or exp["max_bandwidth"] <= 0:
        raise ValueError("bandwidth values must be > 0")

    if exp["min_bandwidth"] > exp["max_bandwidth"]:
        raise ValueError("min_bandwidth cannot exceed max_bandwidth")

    if exp["min_peer_incoming_bandwidth"] <= 0 or exp["max_peer_incoming_bandwidth"] <= 0:
        raise ValueError("peer incoming bandwidth values must be > 0")

    if exp["min_peer_incoming_bandwidth"] > exp["max_peer_incoming_bandwidth"]:
        raise ValueError(
            "min_peer_incoming_bandwidth cannot exceed max_peer_incoming_bandwidth"
        )

    if exp["min_peer_outgoing_bandwidth"] <= 0 or exp["max_peer_outgoing_bandwidth"] <= 0:
        raise ValueError("peer outgoing bandwidth values must be > 0")

    if exp["min_peer_outgoing_bandwidth"] > exp["max_peer_outgoing_bandwidth"]:
        raise ValueError(
            "min_peer_outgoing_bandwidth cannot exceed max_peer_outgoing_bandwidth"
        )

    if exp["min_chunks_per_shard"] > exp["chunks_per_shard"]:
        raise ValueError("min_chunks_per_shard cannot exceed chunks_per_shard")


experiments = []

for idx, combo in enumerate(itertools.product(
    params["seed"],
    params["num_peers"],
    params["num_shards"],
    params["chunks_per_shard"],
    params["file_count"],
    params["size_variation"],
    params["total_mb"],
    params["chunk_kb"],
    params["target_dup"],
    params["tier_rep_range"],
    params["num_tiers"],
    params["nk"],
    params["min_bandwidth"],
    params["max_bandwidth"],
    params["min_peer_incoming_bandwidth"],
    params["max_peer_incoming_bandwidth"],
    params["min_peer_outgoing_bandwidth"],
    params["max_peer_outgoing_bandwidth"],
    params["min_chunks_per_shard"],
), start=1):

    (
        seed,
        num_peers,
        num_shards,
        chunks_per_shard,
        file_count,
        size_variation,
        total_mb,
        chunk_kb,
        target_dup,
        tier_rep_range,
        num_tiers,
        nk,
        min_bandwidth,
        max_bandwidth,
        min_peer_incoming_bandwidth,
        max_peer_incoming_bandwidth,
        min_peer_outgoing_bandwidth,
        max_peer_outgoing_bandwidth,
        min_chunks_per_shard,
    ) = combo

    n, k = nk

    exp = {
        "name": f"exp{idx}",
        "seed": seed,

        "num_peers": num_peers,
        "num_shards": num_shards,
        "chunks_per_shard": chunks_per_shard,

        "file_count": file_count,
        "size_variation": size_variation,
        "total_mb": total_mb,
        "chunk_kb": chunk_kb,

        "target_dup": target_dup,
        "num_tiers": num_tiers,
        "n": n,
        "k": k,

        "min_bandwidth": min_bandwidth,
        "max_bandwidth": max_bandwidth,

        "min_peer_incoming_bandwidth": min_peer_incoming_bandwidth,
        "max_peer_incoming_bandwidth": max_peer_incoming_bandwidth,

        "min_peer_outgoing_bandwidth": min_peer_outgoing_bandwidth,
        "max_peer_outgoing_bandwidth": max_peer_outgoing_bandwidth,

        "min_chunks_per_shard": min_chunks_per_shard,
    }

    total_slots = num_shards * chunks_per_shard
    total_dup_slots = int(total_slots * target_dup)

    if target_dup != 0.0:
        tiers = generate_replication_tiers_zipf(
            total_dup_slots=total_dup_slots,
            tier_rep_range=tier_rep_range,
            seed=seed,
            num_tiers=num_tiers,
            skew_replication=True,
        )

        tiers = aggregate_replication_tiers(tiers)
        exp["replication_tiers"] = FlowList(copy.deepcopy(tiers))
    else:
        exp["replication_tiers"] = FlowList([])

    try:
        validate_experiment(exp)
    except ValueError as e:
        print(f"Skipping {exp['name']}: {e}")
        continue

    experiments.append(exp)


with open("experiments.yaml", "w") as f:
    yaml.dump(
        {"experiments": experiments},
        f,
        sort_keys=False,
        default_flow_style=False,
    )


print(f"Generated {len(experiments)} valid experiments")