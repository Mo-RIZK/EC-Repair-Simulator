import os
import random
from typing import Dict, List, Set, Tuple
from collections import defaultdict, Counter
import pandas as pd
from matplotlib import pyplot as plt

from models import Shard, SystemState


class SystemBuilder:
    def __init__(
        self,
        num_peers: int,
        num_shards: int,
        chunks_per_shard: int,
        target_dup: float,
        replication_tiers: list,
        min_bandwidth: float,
        max_bandwidth: float,
        min_peer_incoming_bandwidth: float,
        max_peer_incoming_bandwidth: float,
        min_peer_outgoing_bandwidth: float,
        max_peer_outgoing_bandwidth: float,
        min_chunks_per_shard: int = 10,
        seed: int | None = None,
    ):
        self.num_peers = num_peers
        self.num_shards = num_shards
        self.chunks_per_shard = chunks_per_shard
        self.target_dup = target_dup
        self.replication_tiers = replication_tiers
        self.min_bandwidth = min_bandwidth
        self.max_bandwidth = max_bandwidth
        self.min_peer_incoming_bandwidth = min_peer_incoming_bandwidth
        self.max_peer_incoming_bandwidth = max_peer_incoming_bandwidth
        self.min_peer_outgoing_bandwidth = min_peer_outgoing_bandwidth
        self.max_peer_outgoing_bandwidth = max_peer_outgoing_bandwidth
        self.min_chunks_per_shard = min_chunks_per_shard
        self.seed = seed

        if seed is not None:
            random.seed(seed)

    def build(self, n: int | None = None, k: int | None = None) -> SystemState:
        self._validate()

        if self.seed is not None:
            random.seed(self.seed)

        if n is not None and k is not None:
            stripe_size = n + k
            if stripe_size > self.num_peers:
                raise ValueError(
                    f"n+k ({stripe_size}) exceeds number of peers ({self.num_peers})"
                )

            peers = self._init_peers_and_shards_zero_capacity()
            stripes = self._assign_stripes_and_capacities_balanced(
                peers=peers,
                n=n,
                k=k,
            )
        else:
            peers = self._init_peers_and_shards_per_shard_capacity()
            stripes = {}

        shard_list = [s for shards in peers.values() for s in shards]
        total_slots = sum(shard.capacity for shard in shard_list)

        bandwidth_matrix = self._build_bandwidth_matrix(peers)
        incoming_bandwidths, outgoing_bandwidths = self._build_peer_bandwidth_maps(peers)

        universe_1, arranged_universe = self._build_arranged_universe(total_slots)
        self._validate_arranged_universe_feasibility(arranged_universe)

        peer_elements = self._place_elements(peers, arranged_universe)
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

    def assign_stripes_random_balanced(
        self,
        state: SystemState,
        n: int,
        k: int,
    ) -> Dict[int, List[Tuple[str, int]]]:
        """
        Kept for compatibility.

        Important:
        If you want all shards in the same stripe to have the same capacity,
        call `build(n=n, k=k)` and do NOT call this method afterward.

        This method only assigns stripe ids and does not retroactively fix
        capacities or rebuild placement.
        """
        stripe_size = n + k
        stripes: Dict[int, List[Tuple[str, int]]] = {}
        peer_list = list(state.peers.keys())
        peer_usage = Counter()
        peer_cursors = {p: 0 for p in state.peers}

        stripe_id = 0
        total_shards = sum(len(shards) for shards in state.peers.values())

        while sum(peer_cursors.values()) < total_shards:
            stripe = []

            min_usage = min(peer_usage[p] for p in peer_list)
            least_used_peers = [p for p in peer_list if peer_usage[p] == min_usage]

            selected_peers = random.sample(
                least_used_peers,
                min(stripe_size, len(least_used_peers))
            )

            if len(selected_peers) < stripe_size:
                remaining = stripe_size - len(selected_peers)
                other_peers = [p for p in peer_list if p not in selected_peers]
                selected_peers.extend(
                    random.sample(other_peers, min(remaining, len(other_peers)))
                )

            for p in selected_peers:
                if peer_cursors[p] < len(state.peers[p]):
                    shard = state.peers[p][peer_cursors[p]]
                    peer_cursors[p] += 1
                    shard.stripe = stripe_id
                    stripe.append((p, shard.index))
                    peer_usage[p] += 1

            stripes[stripe_id] = stripe
            stripe_id += 1

        state.stripes = stripes
        return stripes

    def _validate(self) -> None:
        if self.chunks_per_shard < self.min_chunks_per_shard:
            raise ValueError(
                f"chunks_per_shard ({self.chunks_per_shard}) must be >= "
                f"min_chunks_per_shard ({self.min_chunks_per_shard})"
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
        if self.num_peers <= 0:
            raise ValueError("num_peers must be > 0")

        if self.num_shards <= 0:
            raise ValueError("num_shards must be > 0")

        if self.min_chunks_per_shard <= 0:
            raise ValueError("min_chunks_per_shard must be > 0")

        if self.min_chunks_per_shard > self.chunks_per_shard:
            raise ValueError("min_chunks_per_shard cannot exceed chunks_per_shard")

        if self.min_bandwidth <= 0 or self.max_bandwidth <= 0:
            raise ValueError("bandwidth values must be > 0")

        if self.min_bandwidth > self.max_bandwidth:
            raise ValueError("min_bandwidth cannot exceed max_bandwidth")

    def _init_peers_and_shards_per_shard_capacity(self) -> Dict[str, List[Shard]]:
        peers: Dict[str, List[Shard]] = {f"P{p}": [] for p in range(self.num_peers)}
        shard_idx = 0
        shards_per_peer = self.num_shards // self.num_peers
        extra = self.num_shards % self.num_peers

        for i, peer in enumerate(sorted(peers.keys())):
            count = shards_per_peer + (1 if i < extra else 0)
            for _ in range(count):
                shard_capacity = random.randint(
                    self.min_chunks_per_shard,
                    self.chunks_per_shard
                )
                peers[peer].append(
                    Shard(peer=peer, index=shard_idx, capacity=shard_capacity)
                )
                shard_idx += 1

        return peers

    def _init_peers_and_shards_zero_capacity(self) -> Dict[str, List[Shard]]:
        """
        Initialize shards with zero capacity first.
        Capacities will be assigned stripe-by-stripe later.
        """
        peers: Dict[str, List[Shard]] = {f"P{p}": [] for p in range(self.num_peers)}
        shard_idx = 0
        shards_per_peer = self.num_shards // self.num_peers
        extra = self.num_shards % self.num_peers

        for i, peer in enumerate(sorted(peers.keys())):
            count = shards_per_peer + (1 if i < extra else 0)
            for _ in range(count):
                peers[peer].append(
                    Shard(peer=peer, index=shard_idx, capacity=0)
                )
                shard_idx += 1

        return peers

    def _assign_stripes_and_capacities_balanced(
        self,
        peers: Dict[str, List[Shard]],
        n: int,
        k: int,
    ) -> Dict[int, List[Tuple[str, int]]]:
        """
        Assign stripes first, then sample ONE capacity per stripe and apply it to
        every shard in that stripe.

        This guarantees that all shards belonging to the same stripe have the
        same capacity.

        If the last stripe is partial, all shards in that partial stripe also
        receive one shared capacity.
        """
        stripe_size = n + k
        stripes: Dict[int, List[Tuple[str, int]]] = {}

        peer_list = list(peers.keys())
        peer_usage = Counter()
        peer_cursors = {p: 0 for p in peers}

        stripe_id = 0
        total_shards = sum(len(shards) for shards in peers.values())

        while sum(peer_cursors.values()) < total_shards:
            stripe: List[Tuple[str, int]] = []

            min_usage = min(peer_usage[p] for p in peer_list)
            least_used_peers = [p for p in peer_list if peer_usage[p] == min_usage]

            selected_peers = random.sample(
                least_used_peers,
                min(stripe_size, len(least_used_peers))
            )

            if len(selected_peers) < stripe_size:
                remaining = stripe_size - len(selected_peers)
                other_peers = [p for p in peer_list if p not in selected_peers]
                if other_peers:
                    selected_peers.extend(
                        random.sample(other_peers, min(remaining, len(other_peers)))
                    )

            actual_selected_shards: List[Shard] = []

            for p in selected_peers:
                if peer_cursors[p] < len(peers[p]):
                    shard = peers[p][peer_cursors[p]]
                    peer_cursors[p] += 1
                    actual_selected_shards.append(shard)

            if not actual_selected_shards:
                break

            stripe_capacity = random.randint(
                self.min_chunks_per_shard,
                self.chunks_per_shard
            )

            for shard in actual_selected_shards:
                shard.stripe = stripe_id
                shard.capacity = stripe_capacity
                stripe.append((shard.peer, shard.index))
                peer_usage[shard.peer] += 1

            stripes[stripe_id] = stripe
            stripe_id += 1

        return stripes

    def _build_bandwidth_matrix(self, peers: Dict[str, List[Shard]]) -> Dict[Tuple[str, str], float]:
        bandwidth_matrix: Dict[Tuple[str, str], float] = {}
        peer_names = sorted(peers.keys())

        for i in range(len(peer_names)):
            for j in range(i, len(peer_names)):
                p1 = peer_names[i]
                p2 = peer_names[j]

                if p1 == p2:
                    bw = float("inf")
                else:
                    bw = random.uniform(self.min_bandwidth, self.max_bandwidth)

                bandwidth_matrix[(p1, p2)] = bw
                bandwidth_matrix[(p2, p1)] = bw

        return bandwidth_matrix

    def _build_peer_bandwidth_maps(
            self,
            peers: Dict[str, List[Shard]],
    ) -> tuple[Dict[str, float], Dict[str, float]]:

        peer_names = sorted(peers.keys())

        incoming_bandwidths = {
            peer: random.uniform(
                self.min_peer_incoming_bandwidth,
                self.max_peer_incoming_bandwidth
            )
            for peer in peer_names
        }

        outgoing_bandwidths = {
            peer: random.uniform(
                self.min_peer_outgoing_bandwidth,
                self.max_peer_outgoing_bandwidth
            )
            for peer in peer_names
        }

        return incoming_bandwidths, outgoing_bandwidths
    def _build_arranged_universe(self, total_slots: int) -> tuple[List[str], List[str]]:
        num_unique = int(total_slots * (1 - self.target_dup))
        universe_1 = [f"u{i}" for i in range(num_unique)]

        universe_new = universe_1.copy()
        empty_slots = total_slots - len(universe_new)
        universe_offset = 0

        for perc, rep in self.replication_tiers:
            tier_slots = int(empty_slots * perc)
            if tier_slots <= 0:
                continue

            num_elements_to_replicate = max(1, tier_slots // rep)

            start = universe_offset
            end = min(start + num_elements_to_replicate, len(universe_1))
            tier_elements = universe_1[start:end]
            universe_offset = end

            replicated: List[str] = []
            for el in tier_elements:
                replicated.extend([el] * rep)

            if len(replicated) < tier_slots and replicated:
                replicated.extend(replicated[:tier_slots - len(replicated)])
            elif len(replicated) > tier_slots:
                replicated = replicated[:tier_slots]

            universe_new.extend(replicated)

        if len(universe_new) < total_slots:
            remaining = total_slots - len(universe_new)
            if not universe_1:
                raise ValueError("No base elements available to fill remaining slots.")
            for i in range(remaining):
                universe_new.append(universe_1[i % len(universe_1)])

        if len(universe_new) > total_slots:
            universe_new = universe_new[:total_slots]

        counts = Counter(universe_new)
        freq_groups = defaultdict(list)

        for el in universe_new:
            freq_groups[counts[el]].append(el)

        for freq in freq_groups:
            freq_groups[freq] = sorted(freq_groups[freq])

        group_keys = sorted(freq_groups.keys(), reverse=True)
        remaining_groups: List[List[str]] = [freq_groups[freq][:] for freq in group_keys]

        arranged_universe: List[str] = []
        while remaining_groups:
            current_group = remaining_groups.pop(0)
            arranged_universe.extend(current_group)
            # keep deterministic group order afterward; no shuffle

        return universe_1, arranged_universe

    def _validate_arranged_universe_feasibility(self, arranged_universe: List[str]) -> None:
        """
        Under peer uniqueness, one peer can host at most one copy of a given element.
        Therefore every element multiplicity must be <= num_peers.
        """
        counts = Counter(arranged_universe)
        too_many = [(el, cnt) for el, cnt in counts.items() if cnt > self.num_peers]

        if too_many:
            raise ValueError(
                "Infeasible arranged universe: some elements require more copies than "
                f"available peers. Examples: {too_many[:10]}"
            )

    def _place_elements(self, peers: Dict[str, List[Shard]], arranged_universe: List[str]) -> Dict[str, Set[str]]:
        """
        Place all elements fully while enforcing peer uniqueness.

        Strategy
        --------
        1. Count multiplicity of each element.
        2. Place higher-multiplicity elements first.
        3. Choose distinct peers with the largest remaining capacity.
        4. On each chosen peer, place into the shard with the most free space.

        This either succeeds fully or raises an error.
        """
        peer_elements: Dict[str, Set[str]] = {p: set() for p in peers}

        shard_remaining: Dict[int, int] = {}
        for shard_list in peers.values():
            for shard in shard_list:
                shard_remaining[shard.index] = shard.capacity

        counts = Counter(arranged_universe)

        infeasible = [(el, cnt) for el, cnt in counts.items() if cnt > self.num_peers]
        if infeasible:
            raise ValueError(
                "Infeasible placement: some elements require more copies than available peers. "
                f"Examples: {infeasible[:10]}"
            )

        elements_by_difficulty = sorted(
            counts.items(),
            key=lambda x: (-x[1], x[0])
        )

        for el, copies_needed in elements_by_difficulty:
            candidate_peers: List[Tuple[str, int]] = []

            for peer, shard_list in peers.items():
                if el in peer_elements[peer]:
                    continue

                peer_free_capacity = sum(
                    shard_remaining[shard.index] for shard in shard_list
                )
                if peer_free_capacity > 0:
                    candidate_peers.append((peer, peer_free_capacity))

            if len(candidate_peers) < copies_needed:
                raise ValueError(
                    f"Placement failed for element {el}: need {copies_needed} distinct peers, "
                    f"but only {len(candidate_peers)} feasible peers remain."
                )

            candidate_peers.sort(key=lambda x: (-x[1], x[0]))
            selected_peers = [peer for peer, _ in candidate_peers[:copies_needed]]

            for peer in selected_peers:
                candidate_shards = [
                    shard for shard in peers[peer]
                    if shard_remaining[shard.index] > 0
                ]

                if not candidate_shards:
                    raise ValueError(
                        f"Placement failed unexpectedly: peer {peer} selected for {el} "
                        "but has no shard with remaining capacity."
                    )

                candidate_shards.sort(
                    key=lambda s: (-shard_remaining[s.index], s.index)
                )
                chosen_shard = candidate_shards[0]

                chosen_shard.elements.add(el)
                peer_elements[peer].add(el)
                shard_remaining[chosen_shard.index] -= 1

        total_capacity = sum(shard.capacity for shard_list in peers.values() for shard in shard_list)
        total_placed = sum(len(shard.elements) for shard_list in peers.values() for shard in shard_list)

        if total_placed != total_capacity:
            raise ValueError(
                f"Placement integrity error: placed {total_placed} elements, "
                f"expected {total_capacity}."
            )

        return peer_elements

    def _build_element_to_peers(self, peers: Dict[str, List[Shard]]) -> Dict[str, Set[str]]:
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

        results.append({
            "shard": shard_a.index,
            "peer": shard_a.peer,
            "stripe": shard_a.stripe,
            "num_chunks": len(A),
            "most_similar_shard": most_similar_shard.index if most_similar_shard else None,
            "most_similar_peer": most_similar_shard.peer if most_similar_shard else None,
            "most_similar_stripe": most_similar_shard.stripe if most_similar_shard else None,
            "common_chunks": common_with_best,
            "max_similarity_percent": max_similarity,
        })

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
    #plt.title("CDF of Maximum Per-Shard Similarity", fontsize=18)
    plt.xticks(fontsize=18)
    plt.yticks(fontsize=18)
    plt.grid(True)
    plt.tight_layout()
    plt.savefig(pdf_path, bbox_inches="tight")
    plt.close()

    print(f"Saved similarity CSV: {csv_path}")
    print(f"Saved similarity CDF: {pdf_path}")

    return df
