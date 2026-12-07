import random
from typing import Dict, List, Set, Tuple
from collections import defaultdict


from models import Shard, SystemState


class SystemBuilder:
    def __init__(
        self,
        num_peers: int,
        chunks_per_shard: int,
        target_dup: float,
        network: dict,
        total_mb: int,
        chunk_kb: int,
        file_count: int = 40,
        size_variation: float = 0.0,
        seed: int | None = None,
    ):
        self.num_peers = num_peers
        self.chunks_per_shard = chunks_per_shard
        self.target_dup = target_dup
        self.total_chunks = (total_mb * 1024) // chunk_kb
        self.file_count = file_count
        self.size_variation = size_variation

        self.seed = seed

        self.network = network
        self.files: Dict[str, List[str]] = {}
        self.file_shards: Dict[str, List[int]] = {}

        # Preserve the original (pre-EC) workload across repeated builds.
        self.original_total_chunks = self.total_chunks

        if seed is not None:
            random.seed(seed)

    @classmethod
    def from_config(cls, config):
        """Construct the file-based builder from a YAML experiment."""
        network = config["network"]
        return cls(
            **{key: config[key] for key in (
                "num_peers", "chunks_per_shard", "target_dup",
                "total_mb", "chunk_kb", "file_count", "size_variation", "seed"
            )},
            network=network,
        )

    def _configure_network(self):
        """Generate endpoint capacities in MiB/s from configuration in Mbit/s."""
        net = self.network
        lo, hi = net["upload_mbps"]
        rlo, rhi = net.get("download_ratio", [1, 2])
        pairwise = net["pairwise_mbps"]
        if not (0 < lo <= hi and 0 < rlo <= rhi and pairwise > 0):
            raise ValueError("Invalid network capacities or download ratio")
        rng = random.Random(self.seed)
        factor = 1_000_000 / (8 * 1024**2)
        explicit = net.get("upload_values_mbps")
        if explicit is not None:
            if not explicit or any(v <= 0 for v in explicit):
                raise ValueError("Upload values must be positive")
            uploads = [explicit[i % len(explicit)] * factor
                       for i in range(self.num_peers)]
        else:
            uploads = [rng.uniform(lo, hi) * factor
                       for _ in range(self.num_peers)]
        self.manual_outgoing_bandwidths = uploads
        self.manual_incoming_bandwidths = [
            upload * rng.uniform(rlo, rhi) for upload in uploads
        ]
        self.manual_pairwise_bandwidths = [pairwise * factor]

    def build(
        self,
        n: int,
        k: int,
        fixed_peer: str = "P0",
        shuffle_allocs: bool = True,
    ) -> SystemState:
        self.total_chunks = self.original_total_chunks
        self._validate(n=n, k=k)

        if self.seed is not None:
            random.seed(self.seed)

        universe_1, arranged_universe = self._build_files_and_arranged_universe(n, k)

        peers, stripes = self._create_file_based_shards(
            n=n,
            k=k,
            fixed_peer=fixed_peer,
            shuffle_allocs=shuffle_allocs,
        )

        self._configure_network()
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

    def _build_files_and_arranged_universe(self, n: int, k: int) -> tuple[List[str], List[str]]:
        # Split the original workload into files before adding EC overhead.
        original_file_sizes = self._generate_file_sizes(self.original_total_chunks)
        self.original_file_sizes = dict(
            (f"file_{i}", size) for i, size in enumerate(original_file_sizes)
        )
        # Each stripe has n data and k parity shards of equal capacity.
        # Round the final stripe of each file up to a whole chunk per shard.
        file_sizes = [((size + n - 1) // n) * (n + k)
                      for size in original_file_sizes]
        self.total_chunks = sum(file_sizes)
        unique_chunks_count = int(self.total_chunks * (1 - self.target_dup))

        if unique_chunks_count < 1:
            raise ValueError("target_dup too high: no unique chunks would be created")

        universe_1 = [f"u{i}" for i in range(unique_chunks_count)]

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

                # Keep the fixed failure peer in a data-shard slot, never a
                # parity slot. The rotating peers still receive all other slots.
                fixed_index = selected.index(fixed_peer)
                if fixed_index >= n:
                    selected[fixed_index], selected[0] = selected[0], selected[fixed_index]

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
    def _build_bandwidth_matrix(self, peers):
        """Construct symmetric pairwise link capacities in MiB/s."""
        capacity = self.manual_pairwise_bandwidths[0]
        return {(src, dst): float("inf") if src == dst else capacity
                for src in peers for dst in peers}

    def _build_peer_bandwidth_maps(self, peers):
        names = sorted(peers, key=lambda peer: int(peer[1:]))
        return (dict(zip(names, self.manual_incoming_bandwidths)),
                dict(zip(names, self.manual_outgoing_bandwidths)))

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
