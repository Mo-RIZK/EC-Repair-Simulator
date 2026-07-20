import os
import random
from typing import Dict, List, Set, Tuple
from collections import defaultdict

import pandas as pd
from matplotlib import pyplot as plt

from models import Shard, SystemState


class SystemBuilder_n:
    def __init__(
        self,
        num_peers: int,
        chunks_per_shard: int,
        target_dup: float,
        min_bandwidth: float,
        max_bandwidth: float,
        min_peer_incoming_bandwidth: float,
        max_peer_incoming_bandwidth: float,
        min_peer_outgoing_bandwidth: float,
        max_peer_outgoing_bandwidth: float,
        total_mb: int,
        chunk_kb: int,
        file_count: int = 40,
        size_variation: float = 0.0,
        seed: int | None = None,
        total_chunks: int | None = None,

        # Manual bandwidth lists
        manual_pairwise_bandwidths: list[float] | None = None,
        manual_incoming_bandwidths: list[float] | None = None,
        manual_outgoing_bandwidths: list[float] | None = None,
    ):
        self.num_peers = num_peers
        self.chunks_per_shard = chunks_per_shard
        self.target_dup = target_dup
        self.total_chunks = total_chunks
        self.file_count = file_count
        self.size_variation = size_variation

        self.min_bandwidth = min_bandwidth
        self.max_bandwidth = max_bandwidth
        self.min_peer_incoming_bandwidth = min_peer_incoming_bandwidth
        self.max_peer_incoming_bandwidth = max_peer_incoming_bandwidth
        self.min_peer_outgoing_bandwidth = min_peer_outgoing_bandwidth
        self.max_peer_outgoing_bandwidth = max_peer_outgoing_bandwidth

        self.total_mb = total_mb
        self.chunk_kb = chunk_kb
        self.seed = seed

        self.manual_pairwise_bandwidths = manual_pairwise_bandwidths
        self.manual_incoming_bandwidths = manual_incoming_bandwidths
        self.manual_outgoing_bandwidths = manual_outgoing_bandwidths

        self.files: Dict[str, List[str]] = {}
        self.file_shards: Dict[str, List[int]] = {}

        if self.total_chunks is None:
            self.total_chunks = (total_mb * 1024) // chunk_kb

        if seed is not None:
            random.seed(seed)

    def build(
        self,
        n: int,
        k: int,
        fixed_peer: str = "P0",
        shuffle_allocs: bool = True,
    ) -> SystemState:
        self._validate(n=n, k=k)

        if self.seed is not None:
            random.seed(self.seed)

        universe_1, arranged_universe = self._build_files_and_arranged_universe()

        peers, stripes = self._create_file_based_shards(
            n=n,
            k=k,
            fixed_peer=fixed_peer,
            shuffle_allocs=shuffle_allocs,
        )

        bandwidth_matrix = self._build_bandwidth_matrix(peers)
        incoming_bandwidths, outgoing_bandwidths = self._build_peer_bandwidth_maps(peers)
        peer_elements = self._place_elements_file_order(peers)
        element_to_peers = self._build_element_to_peers(peers)

        return SystemState(
            peers=peers,
            peer_elements=peer_elements,
            element_to_peers=element_to_peers,
            universe_1=universe_1,
            arranged_universe=arranged_universe,
            bandwidth_matrix=bandwidth_matrix,
            incoming_bandwidths=incoming_bandwidths,
            outgoing_bandwidths=outgoing_bandwidths,
            stripes=stripes,
        )

    def _build_files_and_arranged_universe(self) -> tuple[List[str], List[str]]:
        unique_chunks_count = int(self.total_chunks * (1 - self.target_dup))

        if unique_chunks_count < 1:
            raise ValueError("target_dup too high: no unique chunks would be created")

        universe_1 = [f"u{i}" for i in range(unique_chunks_count)]
        file_sizes = self._generate_file_sizes(self.total_chunks)

        self.files = {}
        arranged_universe: List[str] = []

        unique_pool = universe_1.copy()
        random.shuffle(unique_pool)
        unique_idx = 0

        for file_idx, file_size in enumerate(file_sizes):
            file_name = f"file_{file_idx}"
            chunks: List[str] = []

            for _ in range(file_size):
                if unique_idx < len(unique_pool):
                    el = unique_pool[unique_idx]
                    unique_idx += 1
                else:
                    el = random.choice(universe_1)

                chunks.append(el)

            self.files[file_name] = chunks
            arranged_universe.extend(chunks)

        return universe_1, arranged_universe

    def _generate_file_sizes(self, total_chunks: int) -> List[int]:
        if self.file_count <= 0:
            raise ValueError("file_count must be > 0")

        if total_chunks < self.file_count:
            raise ValueError("total_chunks must be >= file_count")

        file_sizes: List[int] = []

        if self.size_variation == 0:
            base = total_chunks // self.file_count
            extra = total_chunks % self.file_count

            for i in range(self.file_count):
                size = base + (1 if i < extra else 0)
                file_sizes.append(size)

            return file_sizes

        remaining_chunks = total_chunks

        for file_idx in range(self.file_count):
            files_left = self.file_count - file_idx

            if files_left == 1:
                size = remaining_chunks
            else:
                avg = remaining_chunks / files_left
                min_size = int(avg * (1 - self.size_variation))
                max_size = int(avg * (1 + self.size_variation))

                min_size = max(1, min_size)
                max_allowed = remaining_chunks - (files_left - 1)
                max_size = min(max_size, max_allowed)

                if max_size < min_size:
                    raise ValueError(
                        "Cannot satisfy size variation with remaining chunks."
                    )

                size = random.randint(min_size, max_size)

            file_sizes.append(size)
            remaining_chunks -= size

        return file_sizes

    def _create_file_based_shards(
        self,
        n: int,
        k: int,
        fixed_peer: str = "P0",
        shuffle_allocs: bool = True,
    ) -> tuple[Dict[str, List[Shard]], Dict[int, List[Tuple[str, int]]]]:

        stripe_size = n + k

        if stripe_size > self.num_peers:
            raise ValueError(
                f"n+k ({stripe_size}) exceeds number of peers ({self.num_peers})"
            )

        peers: Dict[str, List[Shard]] = {f"P{i}": [] for i in range(self.num_peers)}
        peer_names = sorted(peers.keys(), key=lambda x: int(x[1:]))

        if fixed_peer not in peers:
            raise ValueError(f"fixed_peer {fixed_peer} does not exist")

        rotating_peers = [p for p in peer_names if p != fixed_peer]

        if not rotating_peers:
            raise ValueError("Need at least 2 peers for fixed + rotating allocation")

        stripes: Dict[int, List[Tuple[str, int]]] = {}

        shard_idx = 0
        stripe_id = 0
        window_start = 0

        self.file_shards = {}

        for file_name, chunks in self.files.items():
            remaining = len(chunks)
            self.file_shards[file_name] = []

            while remaining > 0:
                selected = [fixed_peer]

                for i in range(stripe_size - 1):
                    idx = (window_start + i) % len(rotating_peers)
                    selected.append(rotating_peers[idx])

                window_start = (window_start + stripe_size - 1) % len(rotating_peers)

                if shuffle_allocs:
                    rng = random.Random((self.seed or 0) + stripe_id + 20)
                    rng.shuffle(selected)

                full_wave_capacity = self.chunks_per_shard * stripe_size

                if remaining >= full_wave_capacity:
                    equal_shard_size = self.chunks_per_shard
                else:
                    equal_shard_size = (remaining + stripe_size - 1) // stripe_size

                shard_sizes = [equal_shard_size] * stripe_size
                stripes[stripe_id] = []

                for peer, shard_size in zip(selected, shard_sizes):
                    shard = Shard(
                        peer=peer,
                        index=shard_idx,
                        capacity=shard_size,
                        stripe=stripe_id,
                    )

                    peers[peer].append(shard)
                    stripes[stripe_id].append((peer, shard_idx))
                    self.file_shards[file_name].append(shard_idx)

                    shard_idx += 1

                remaining -= min(remaining, sum(shard_sizes))
                stripe_id += 1

        return peers, stripes

    def _place_elements_file_order(
        self,
        peers: Dict[str, List[Shard]],
    ) -> Dict[str, Set[str]]:
        peer_elements: Dict[str, Set[str]] = {p: set() for p in peers}
        shard_by_index: Dict[int, Shard] = {}

        for shard_list in peers.values():
            for shard in shard_list:
                shard_by_index[shard.index] = shard

        for file_name, chunks in self.files.items():
            chunk_idx = 0

            for shard_idx in self.file_shards[file_name]:
                shard = shard_by_index[shard_idx]

                for position in range(shard.capacity):
                    if chunk_idx < len(chunks):
                        el = chunks[chunk_idx]
                        chunk_idx += 1
                    else:
                        el = f"__PAD_{file_name}_shard_{shard.index}_pos_{position}__"

                    shard.elements.add(el)
                    peer_elements[shard.peer].add(el)

            if chunk_idx != len(chunks):
                raise ValueError(
                    f"File placement error for {file_name}: placed {chunk_idx}, "
                    f"expected {len(chunks)}."
                )

        return peer_elements

    def _validate(self, n: int, k: int) -> None:
        if self.num_peers <= 0:
            raise ValueError("num_peers must be > 0")
        if self.chunks_per_shard <= 0:
            raise ValueError("chunks_per_shard must be > 0")
        if self.total_chunks <= 0:
            raise ValueError("total_chunks must be > 0")
        if self.file_count <= 0:
            raise ValueError("file_count must be > 0")
        if not (0 <= self.target_dup < 1):
            raise ValueError("target_dup must be >= 0 and < 1")
        if self.size_variation < 0:
            raise ValueError("size_variation must be >= 0")
        if n <= 0:
            raise ValueError("n must be > 0")
        if k < 0:
            raise ValueError("k must be >= 0")
        if n + k > self.num_peers:
            raise ValueError(
                f"n+k ({n+k}) exceeds number of peers ({self.num_peers})"
            )
        if self.min_peer_incoming_bandwidth <= 0 or self.max_peer_incoming_bandwidth <= 0:
            raise ValueError("peer incoming bandwidth values must be > 0")
        if self.min_peer_incoming_bandwidth > self.max_peer_incoming_bandwidth:
            raise ValueError(
                "min_peer_incoming_bandwidth cannot exceed max_peer_incoming_bandwidth"
            )
        if self.min_peer_outgoing_bandwidth <= 0 or self.max_peer_outgoing_bandwidth <= 0:
            raise ValueError("peer outgoing bandwidth values must be > 0")
        if self.min_peer_outgoing_bandwidth > self.max_peer_outgoing_bandwidth:
            raise ValueError(
                "min_peer_outgoing_bandwidth cannot exceed max_peer_outgoing_bandwidth"
            )
        if self.min_bandwidth <= 0 or self.max_bandwidth <= 0:
            raise ValueError("bandwidth values must be > 0")
        if self.min_bandwidth > self.max_bandwidth:
            raise ValueError("min_bandwidth cannot exceed max_bandwidth")

    def _build_bandwidth_matrix(
            self,
            peers: Dict[str, List[Shard]],
    ) -> Dict[Tuple[str, str], float]:
        bandwidth_matrix: Dict[Tuple[str, str], float] = {}
        peer_names = sorted(peers.keys(), key=lambda x: int(x[1:]))

        manual_values = self.manual_pairwise_bandwidths
        value_index = 0

        for i in range(len(peer_names)):
            for j in range(i, len(peer_names)):
                p1 = peer_names[i]
                p2 = peer_names[j]

                if p1 == p2:
                    bw = float("inf")
                else:
                    if manual_values:
                        bw = manual_values[value_index % len(manual_values)]
                        value_index += 1
                    else:
                        bw = random.uniform(
                            self.min_bandwidth,
                            self.max_bandwidth,
                        )

                bandwidth_matrix[(p1, p2)] = bw
                bandwidth_matrix[(p2, p1)] = bw

        return bandwidth_matrix

    def _build_peer_bandwidth_maps(
            self,
            peers: Dict[str, List[Shard]],
    ) -> tuple[Dict[str, float], Dict[str, float]]:
        peer_names = sorted(peers.keys(), key=lambda x: int(x[1:]))

        incoming_bandwidths = {}
        outgoing_bandwidths = {}

        for idx, peer in enumerate(peer_names):
            if self.manual_incoming_bandwidths:
                incoming_bandwidths[peer] = self.manual_incoming_bandwidths[
                    idx % len(self.manual_incoming_bandwidths)
                    ]
            else:
                incoming_bandwidths[peer] = random.uniform(
                    self.min_peer_incoming_bandwidth,
                    self.max_peer_incoming_bandwidth,
                )

            if self.manual_outgoing_bandwidths:
                outgoing_bandwidths[peer] = self.manual_outgoing_bandwidths[
                    idx % len(self.manual_outgoing_bandwidths)
                    ]
            else:
                outgoing_bandwidths[peer] = random.uniform(
                    self.min_peer_outgoing_bandwidth,
                    self.max_peer_outgoing_bandwidth,
                )

        return incoming_bandwidths, outgoing_bandwidths

    def _build_element_to_peers(
        self,
        peers: Dict[str, List[Shard]],
    ) -> Dict[str, Set[str]]:
        element_to_peers: Dict[str, Set[str]] = defaultdict(set)

        for peer, shard_list in peers.items():
            for shard in shard_list:
                for el in shard.elements:
                    element_to_peers[el].add(peer)

        return element_to_peers


def plot_max_shard_similarity_cdf(
    state: SystemState,
    output_dir: str = "results",
    output_pdf: str = "cdf_max_similarity_per_shard.pdf",
    output_csv: str = "max_similarity_per_shard.csv",
):
    os.makedirs(output_dir, exist_ok=True)

    shards = []

    for peer, shard_list in state.peers.items():
        for shard in shard_list:
            shards.append(shard)

    results = []

    for shard_a in shards:
        A = shard_a.elements

        max_similarity = 0.0
        most_similar_shard = None
        common_with_best = 0

        for shard_b in shards:
            if shard_a.index == shard_b.index:
                continue

            B = shard_b.elements

            if len(A) == 0:
                similarity = 0.0
                common = 0
            else:
                common = len(A & B)
                similarity = (common / len(A)) * 100

            if similarity > max_similarity:
                max_similarity = similarity
                most_similar_shard = shard_b
                common_with_best = common

        results.append(
            {
                "shard": shard_a.index,
                "peer": shard_a.peer,
                "stripe": shard_a.stripe,
                "num_chunks": len(A),
                "most_similar_shard": (
                    most_similar_shard.index if most_similar_shard else None
                ),
                "most_similar_peer": (
                    most_similar_shard.peer if most_similar_shard else None
                ),
                "most_similar_stripe": (
                    most_similar_shard.stripe if most_similar_shard else None
                ),
                "common_chunks": common_with_best,
                "max_similarity_percent": max_similarity,
            }
        )

    df = pd.DataFrame(results)
    df = df.sort_values("max_similarity_percent", ascending=False)

    csv_path = os.path.join(output_dir, output_csv)
    pdf_path = os.path.join(output_dir, output_pdf)

    df.to_csv(csv_path, index=False)

    values = sorted(df["max_similarity_percent"].tolist())
    cdf = [(i + 1) / len(values) for i in range(len(values))]

    plt.figure(figsize=(8, 6))
    plt.plot(values, cdf, marker=".")
    plt.xlabel("Maximum similarity with any other shard (%)", fontsize=18)
    plt.ylabel("CDF", fontsize=18)
    plt.xticks(fontsize=18)
    plt.yticks(fontsize=18)
    plt.grid(True)
    plt.tight_layout()
    plt.savefig(pdf_path, bbox_inches="tight")
    plt.close()

    print(f"Saved similarity CSV: {csv_path}")
    print(f"Saved similarity CDF: {pdf_path}")

    return df


def evaluate_storage_before_repair(
    state: SystemState,
    chunk_kb: int = 256,
):
    peer_storage = {}
    total_unique_chunks_on_peers = 0

    for peer, elements in state.peer_elements.items():
        real_chunks = {
            el for el in elements
            if not str(el).startswith("__PAD_")
        }

        chunk_count = len(real_chunks)
        storage_kb = chunk_count * chunk_kb
        storage_mb = storage_kb / 1024

        peer_storage[peer] = {
            "unique_chunks": chunk_count,
            "storage_kb": storage_kb,
            "storage_mb": storage_mb,
        }

        total_unique_chunks_on_peers += chunk_count

    total_storage_kb = total_unique_chunks_on_peers * chunk_kb
    total_storage_mb = total_storage_kb / 1024

    return {
        "per_peer": peer_storage,
        "total_unique_chunks_on_peers": total_unique_chunks_on_peers,
        "total_storage_kb": total_storage_kb,
        "total_storage_mb": total_storage_mb,
    }