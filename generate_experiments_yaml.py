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
    "seed": [10, 20, 30, 40, 50, 60, 70, 80, 90, 100],
    "num_peers": [50],
    "num_shards": [5000],
    "chunks_per_shard": [100],
    "target_dup": [0.3, 0.5, 0.8],
    "tier_rep_range": [[1, 10]],
    "num_tiers": [5],
    "nk": [(10, 4)],
    "min_bandwidth": [7],
    "max_bandwidth": [8000],
    "peer_incoming_bandwidth": [10000000000000000],
    "peer_outgoing_bandwidth": [10000000000000000],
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
    """
    Generate replication tiers using a stochastic Zipf-law process.

    Method
    ------
    1. Sample Zipf-distributed ranks.
    2. Count how many times each tier rank appears.
    3. Convert counts into tier probabilities.
    4. Allocate exactly total_dup_slots across tiers.
    5. Assign replication factors, higher for heavier tiers.

    This means:
    - seed matters
    - different seeds can produce different replication_tiers
    - tiers still follow a Zipf-like heavy-tail law
    """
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

    # -----------------------------
    # Step 1: Sample from Zipf law
    # -----------------------------
    # We sample many observations, then collapse them into num_tiers bins.
    # More samples => more stable probabilities.
    sample_size = max(1000, num_tiers * 200)
    zipf_samples = np.random.zipf(a=zipf_exponent, size=sample_size)

    # -----------------------------
    # Step 2: Map ranks into tier bins
    # -----------------------------
    # Any sampled rank larger than num_tiers is clipped into the last tier.
    # Tier 1 = highest-frequency tier, tier num_tiers = lowest-frequency tier.
    clipped = np.clip(zipf_samples, 1, num_tiers)

    counts = np.zeros(num_tiers, dtype=int)
    for x in clipped:
        counts[x - 1] += 1

    # If somehow all mass vanished (should not happen), fallback
    if counts.sum() == 0:
        counts[:] = 1

    weights = counts / counts.sum()

    # -----------------------------
    # Step 3: Allocate exact integer duplicate slots
    # -----------------------------
    raw_slots = weights * total_dup_slots
    tier_slots = np.floor(raw_slots).astype(int)
    remainder = total_dup_slots - int(tier_slots.sum())

    fractional_parts = raw_slots - tier_slots
    order = np.argsort(-fractional_parts)  # descending fractional part

    for j in range(remainder):
        tier_slots[order[j % num_tiers]] += 1

    # -----------------------------
    # Step 4: Assign replication factors
    # -----------------------------
    if skew_replication:
        # Sort tiers by allocated mass descending, then assign larger replication
        # factors to heavier tiers.
        tier_order_by_mass = np.argsort(-tier_slots)

        if num_tiers == 1:
            rep_values_sorted = [max_rep]
        else:
            rep_values_sorted = np.linspace(max_rep, min_rep, num=num_tiers)
            rep_values_sorted = np.rint(rep_values_sorted).astype(int).tolist()

        rep_list = [min_rep] * num_tiers
        for rank_idx, tier_idx in enumerate(tier_order_by_mass):
            rep_list[tier_idx] = max(min_rep, min(rep_values_sorted[rank_idx], max_rep))
    else:
        rep_list = [random.randint(min_rep, max_rep) for _ in range(num_tiers)]

    # -----------------------------
    # Step 5: Build tiers
    # -----------------------------
    replication_tiers = [
        [float(tier_slots[i]) / float(total_dup_slots), int(rep_list[i])]
        for i in range(num_tiers)
        if tier_slots[i] > 0
    ]

    # Fix floating-point drift
    total_perc = sum(p[0] for p in replication_tiers)
    if replication_tiers and abs(total_perc - 1.0) > 1e-12:
        replication_tiers[-1][0] += (1.0 - total_perc)

    return replication_tiers


def aggregate_replication_tiers(replication_tiers):
    """
    Merge tiers having the same replication factor by summing their percentages.
    """
    agg = defaultdict(float)

    for perc, rep in replication_tiers:
        agg[rep] += perc

    aggregated = [[round(agg[rep], 6), rep] for rep in sorted(agg.keys(), reverse=True)]

    total = sum(p[0] for p in aggregated)
    if aggregated and abs(total - 1.0) > 1e-12:
        aggregated[-1][0] += (1.0 - total)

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

    if exp["min_bandwidth"] <= 0 or exp["max_bandwidth"] <= 0:
        raise ValueError("bandwidth values must be > 0")

    if exp["min_bandwidth"] > exp["max_bandwidth"]:
        raise ValueError("min_bandwidth cannot exceed max_bandwidth")

    if exp["peer_incoming_bandwidth"] <= 0:
        raise ValueError("peer_incoming_bandwidth must be > 0")

    if exp["peer_outgoing_bandwidth"] <= 0:
        raise ValueError("peer_outgoing_bandwidth must be > 0")

    if exp["min_chunks_per_shard"] > exp["chunks_per_shard"]:
        raise ValueError("min_chunks_per_shard cannot exceed chunks_per_shard")


experiments = []

for idx, combo in enumerate(itertools.product(
    params["seed"],
    params["num_peers"],
    params["num_shards"],
    params["chunks_per_shard"],
    params["target_dup"],
    params["tier_rep_range"],
    params["num_tiers"],
    params["nk"],
    params["min_bandwidth"],
    params["max_bandwidth"],
    params["peer_incoming_bandwidth"],
    params["peer_outgoing_bandwidth"],
    params["min_chunks_per_shard"],
), start=1):

    (
        seed,
        num_peers,
        num_shards,
        chunks_per_shard,
        target_dup,
        tier_rep_range,
        num_tiers,
        nk,
        min_bandwidth,
        max_bandwidth,
        peer_incoming_bandwidth,
        peer_outgoing_bandwidth,
        min_chunks_per_shard,
    ) = combo

    n, k = nk

    exp = {
        "name": f"exp{idx}",
        "seed": seed,
        "num_peers": num_peers,
        "num_shards": num_shards,
        "chunks_per_shard": chunks_per_shard,
        "target_dup": target_dup,
        "num_tiers": num_tiers,
        "n": n,
        "k": k,
        "min_bandwidth": min_bandwidth,
        "max_bandwidth": max_bandwidth,
        "peer_incoming_bandwidth": peer_incoming_bandwidth,
        "peer_outgoing_bandwidth": peer_outgoing_bandwidth,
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
            zipf_exponent=2.0,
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