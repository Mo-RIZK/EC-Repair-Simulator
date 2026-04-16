import copy
import random
from abc import ABC, abstractmethod
from collections import defaultdict
from typing import List

from models import RepairResult, SystemState, SimilarityShardSim
from repair_utils import (
    CHUNK_MB,
    ShardRepairJob,
    build_chunk_repair_plans,
    build_stripe_to_peers,
    get_shard_chunk_count,
    simulate_parallel_shard_jobs,
)


def _build_result(
    failed_peer: str,
    target_traffic,
    total_traffic_in: float,
    total_traffic_out: float,
    total_storage_saved: float,
    total_repair_time: float,
    contribution_count,
    contributor_traffic,
) -> RepairResult:
    if contribution_count:
        max_contributor_peer = max(contribution_count, key=contribution_count.get)
        min_contributor_peer = min(contribution_count, key=contribution_count.get)
        max_count = contribution_count[max_contributor_peer]
        min_count = contribution_count[min_contributor_peer]
    else:
        max_contributor_peer = "-"
        min_contributor_peer = "-"
        max_count = 0
        min_count = 0

    total_max_contributor_traffic = (
        max(contributor_traffic.values()) if contributor_traffic else 0.0
    )
    total_min_contributor_traffic = (
        min(contributor_traffic.values()) if contributor_traffic else 0.0
    )

    positive = [v for v in target_traffic.values() if v > 0]
    min_traffic = min(positive) if positive else 0.0
    max_traffic = max(target_traffic.values()) if target_traffic else 0.0
    total_traffic = sum(target_traffic.values())

    return RepairResult(
        failed_peer=failed_peer,
        min_repairing_peer_traffic=min_traffic,
        max_repairing_peer_traffic=max_traffic,
        overall_repair_traffic=total_traffic,
        overall_traffic_in=total_traffic_in,
        overall_traffic_out=total_traffic_out,
        overall_storage_saved=total_storage_saved,
        total_repair_time=total_repair_time,
        max_contributor=f"{max_contributor_peer}:{max_count}",
        min_contributor=f"{min_contributor_peer}:{min_count}",
        total_max_helper_traffic=total_max_contributor_traffic,
        total_min_helper_traffic=total_min_contributor_traffic,
    )


def _helper_effective_score(
    helper: str,
    repair_peer: str,
    state: SystemState,
) -> float:
    """
    Helper score considering:
    1. pairwise link bandwidth helper -> repair_peer
    2. helper outgoing bandwidth
    3. repair peer incoming bandwidth
    """
    if helper == repair_peer:
        return float("inf")

    link_bw = state.bandwidth_matrix.get((helper, repair_peer), 0.0)
    helper_out = state.outgoing_bandwidths.get(helper, 0.0)
    repair_in = state.incoming_bandwidths.get(repair_peer, 0.0)

    return min(link_bw, helper_out, repair_in)


def _select_best_helpers(
    eligible_helpers,
    repair_peer: str,
    n: int,
    state: SystemState,
):
    return sorted(
        eligible_helpers,
        key=lambda h: (-_helper_effective_score(h, repair_peer, state), h)
    )[:n]


def _choose_overlap_then_load_peer(
    candidate_peers,
    shard,
    state: SystemState,
    failed_peer: str,
    peer_load,
):
    """
    Select peer by:
    1. maximum overlap
    2. minimum load
    3. lexicographic peer id
    """
    overlap_count = defaultdict(int)

    for el in shard.elements:
        for p in state.element_to_peers.get(el, set()):
            if p != failed_peer:
                overlap_count[p] += 1

    if overlap_count:
        max_overlap = max(overlap_count.values())
        tied_peers = [p for p, v in overlap_count.items() if v == max_overlap]
        best_peer = sorted(tied_peers, key=lambda p: (peer_load[p], p))[0]
        local_chunk_count = overlap_count[best_peer]
        return best_peer, local_chunk_count

    best_peer = sorted(candidate_peers, key=lambda p: (peer_load[p], p))[0]
    return best_peer, 0


class RepairStrategy(ABC):
    @abstractmethod
    def run(self, state: SystemState, failed_peer: str, n: int, k: int) -> RepairResult:
        raise NotImplementedError


class BalancedStrategy(RepairStrategy):
    def run(self, state: SystemState, failed_peer: str, n: int, k: int) -> RepairResult:
        print("In Balanced !!!")
        stripe_to_peers = build_stripe_to_peers(state.peers)
        peer_list = sorted(state.peers.keys())

        shards = [s for s in state.peers[failed_peer] if s.elements]
        if not shards:
            return _build_result(
                failed_peer=failed_peer,
                target_traffic=defaultdict(float),
                total_traffic_in=0.0,
                total_traffic_out=0.0,
                total_storage_saved=0.0,
                total_repair_time=0.0,
                contribution_count=defaultdict(int),
                contributor_traffic=defaultdict(float),
            )

        eligible_repair_peers = [p for p in peer_list if p != failed_peer]
        repair_load = {p: 0 for p in eligible_repair_peers}

        contribution_count = defaultdict(int)
        contributor_traffic = defaultdict(float)
        target_traffic = defaultdict(float)

        total_storage_saved = 0.0
        total_traffic_in = 0.0
        total_traffic_out = 0.0

        shard_jobs: List[ShardRepairJob] = []

        for shard in shards:
            min_load = min(repair_load.values())
            candidate_peers = [p for p in eligible_repair_peers if repair_load[p] == min_load]
            repair_peer = random.choice(candidate_peers)
            repair_load[repair_peer] += 1

            eligible_helpers = stripe_to_peers.get(shard.stripe, set()) - {failed_peer}
            if len(eligible_helpers) < n:
                continue

            selected_helpers = _select_best_helpers(
                eligible_helpers=eligible_helpers,
                repair_peer=repair_peer,
                n=n,
                state=state,
            )

            for p in selected_helpers:
                contribution_count[p] += 1

            shard_chunk_count = get_shard_chunk_count(shard)
            if shard_chunk_count == 0:
                continue

            overlap = len(shard.elements & state.peer_elements.get(repair_peer, set()))
            local_chunk_count = overlap
            direct_chunk_count = 0
            missing_chunk_count = shard_chunk_count - local_chunk_count

            traffic_in = missing_chunk_count * len(selected_helpers) * CHUNK_MB

            output_target_peer = None
            traffic_out = 0.0
            if shard.stripe is not None and repair_peer in stripe_to_peers[shard.stripe]:
                outside_peers = set(peer_list) - stripe_to_peers[shard.stripe]
                if outside_peers:
                    output_target_peer = max(
                        outside_peers,
                        key=lambda p: state.bandwidth_matrix.get((repair_peer, p), 0.0)
                    )
                    traffic_out = shard_chunk_count * CHUNK_MB

            target_traffic[repair_peer] += traffic_in + traffic_out
            total_traffic_in += traffic_in
            total_traffic_out += traffic_out

            if traffic_out == 0.0:
                total_storage_saved += local_chunk_count * CHUNK_MB

            for p in selected_helpers:
                contributor_traffic[p] += missing_chunk_count * CHUNK_MB

            plans = build_chunk_repair_plans(
                repair_peer=repair_peer,
                selected_helpers=selected_helpers,
                other_element_sources=[],
                local_chunk_count=local_chunk_count,
                missing_chunk_count=missing_chunk_count,
                output_target_peer=output_target_peer,
            )

            shard_jobs.append(
                ShardRepairJob(
                    job_id=f"{failed_peer}:{shard.index}",
                    plans=plans,
                    metadata={"repair_peer": repair_peer},
                )
            )

        completion_times, _ = simulate_parallel_shard_jobs(
            jobs=shard_jobs,
            bandwidth_matrix=state.bandwidth_matrix,
            incoming_bandwidths=state.incoming_bandwidths,
            outgoing_bandwidths=state.outgoing_bandwidths,
        )

        total_repair_time = max(completion_times.values()) if completion_times else 0.0

        return _build_result(
            failed_peer=failed_peer,
            target_traffic=target_traffic,
            total_traffic_in=total_traffic_in,
            total_traffic_out=total_traffic_out,
            total_storage_saved=total_storage_saved,
            total_repair_time=total_repair_time,
            contribution_count=contribution_count,
            contributor_traffic=contributor_traffic,
        )


class SimAwarePeerStrategy(RepairStrategy):
    def run(self, state: SystemState, failed_peer: str, n: int, k: int) -> RepairResult:
        print("In Sim aware Peer !!!")
        stripe_to_peers = build_stripe_to_peers(state.peers)
        peer_list = sorted(state.peers.keys())

        target_traffic = defaultdict(float)
        total_storage_saved = 0.0
        total_traffic_in = 0.0
        total_traffic_out = 0.0

        contribution_count = defaultdict(int)
        contributor_traffic = defaultdict(float)

        shard_jobs: List[ShardRepairJob] = []
        peer_load = {p: 0 for p in peer_list if p != failed_peer}

        sorted_shards = sorted(state.peers[failed_peer], key=lambda s: s.index)

        for shard in sorted_shards:
            if not shard.elements or shard.stripe is None:
                continue

            shard_size = get_shard_chunk_count(shard)
            if shard_size == 0:
                continue

            candidate_peers = [p for p in state.peers if p != failed_peer]
            if not candidate_peers:
                continue

            best_peer, local_chunk_count = _choose_overlap_then_load_peer(
                candidate_peers=candidate_peers,
                shard=shard,
                state=state,
                failed_peer=failed_peer,
                peer_load=peer_load,
            )
            peer_load[best_peer] += 1

            direct_chunk_count = 0
            missing_chunk_count = shard_size - local_chunk_count

            eligible_helpers = stripe_to_peers[shard.stripe] - {failed_peer}
            if len(eligible_helpers) < n:
                continue

            selected = _select_best_helpers(
                eligible_helpers=eligible_helpers,
                repair_peer=best_peer,
                n=n,
                state=state,
            )

            for helper in selected:
                contribution_count[helper] += 1

            helper_count = len(selected) if selected else n
            traffic_in = missing_chunk_count * helper_count * CHUNK_MB

            output_target_peer = None
            traffic_out = 0.0
            if shard.stripe is not None and best_peer in stripe_to_peers[shard.stripe]:
                outside_peers = set(peer_list) - stripe_to_peers[shard.stripe]
                if outside_peers:
                    output_target_peer = max(
                        outside_peers,
                        key=lambda p: state.bandwidth_matrix.get((best_peer, p), 0.0)
                    )
                    traffic_out = shard_size * CHUNK_MB

            if traffic_out == 0.0:
                total_storage_saved += local_chunk_count * CHUNK_MB

            target_traffic[best_peer] += traffic_in + traffic_out
            total_traffic_in += traffic_in
            total_traffic_out += traffic_out

            for helper in selected:
                contributor_traffic[helper] += missing_chunk_count * CHUNK_MB

            plans = build_chunk_repair_plans(
                repair_peer=best_peer,
                selected_helpers=[h for h in selected if h != best_peer],
                other_element_sources=[],
                local_chunk_count=local_chunk_count,
                missing_chunk_count=missing_chunk_count,
                output_target_peer=output_target_peer,
            )

            shard_jobs.append(
                ShardRepairJob(
                    job_id=f"{failed_peer}:{shard.index}",
                    plans=plans,
                    metadata={"repair_peer": best_peer},
                )
            )

        completion_times, _ = simulate_parallel_shard_jobs(
            jobs=shard_jobs,
            bandwidth_matrix=state.bandwidth_matrix,
            incoming_bandwidths=state.incoming_bandwidths,
            outgoing_bandwidths=state.outgoing_bandwidths,
        )

        total_repair_time = max(completion_times.values()) if completion_times else 0.0

        return _build_result(
            failed_peer=failed_peer,
            target_traffic=target_traffic,
            total_traffic_in=total_traffic_in,
            total_traffic_out=total_traffic_out,
            total_storage_saved=total_storage_saved,
            total_repair_time=total_repair_time,
            contribution_count=contribution_count,
            contributor_traffic=contributor_traffic,
        )


class SimAwareSystemStrategy(RepairStrategy):
    def run(self, state: SystemState, failed_peer: str, n: int, k: int) -> RepairResult:
        print("In Sim aware System !!!")
        stripe_to_peers = build_stripe_to_peers(state.peers)
        peer_list = sorted(state.peers.keys())

        target_traffic = defaultdict(float)
        total_storage_saved = 0.0
        total_traffic_in = 0.0
        total_traffic_out = 0.0

        contribution_count = defaultdict(int)
        contributor_traffic = defaultdict(float)

        shard_jobs: List[ShardRepairJob] = []
        peer_load = {p: 0 for p in peer_list if p != failed_peer}

        sorted_shards = sorted(state.peers[failed_peer], key=lambda s: s.index)

        for shard in sorted_shards:
            if not shard.elements or shard.stripe is None:
                continue

            shard_size = get_shard_chunk_count(shard)
            if shard_size == 0:
                continue

            candidate_peers = [p for p in state.peers if p != failed_peer]
            if not candidate_peers:
                continue

            # STEP 1: choose highest overlap, tie -> least load, tie -> lexicographic
            best_peer, _ = _choose_overlap_then_load_peer(
                candidate_peers=candidate_peers,
                shard=shard,
                state=state,
                failed_peer=failed_peer,
                peer_load=peer_load,
            )
            peer_load[best_peer] += 1

            # STEP 2: decompose using system-wide availability
            best_peer_elements = state.peer_elements.get(best_peer, set())

            local_chunk_count = 0
            direct_chunk_count = 0
            other_element_sources = []

            for el in shard.elements:
                if el in best_peer_elements:
                    local_chunk_count += 1
                else:
                    candidate_sources = [
                        p for p in state.element_to_peers.get(el, set())
                        if p != failed_peer and p != best_peer
                    ]
                    if candidate_sources:
                        source_peer = sorted(candidate_sources)[0]
                        direct_chunk_count += 1
                        other_element_sources.append(source_peer)

            missing_chunk_count = max(
                0,
                shard_size - local_chunk_count - direct_chunk_count
            )

            # STEP 3: choose helpers by effective 3-way speed
            eligible_helpers = stripe_to_peers[shard.stripe] - {failed_peer}
            if len(eligible_helpers) < n:
                continue

            selected_helpers = _select_best_helpers(
                eligible_helpers=eligible_helpers,
                repair_peer=best_peer,
                n=n,
                state=state,
            )

            # STEP 4: traffic accounting
            helper_count = len(selected_helpers)

            traffic_in = (
                missing_chunk_count * helper_count * CHUNK_MB
                + direct_chunk_count * CHUNK_MB
            )

            output_target_peer = None
            traffic_out = 0.0
            if best_peer in stripe_to_peers[shard.stripe]:
                outside_peers = set(peer_list) - stripe_to_peers[shard.stripe]
                if outside_peers:
                    output_target_peer = sorted(outside_peers)[0]
                    traffic_out = shard_size * CHUNK_MB

            target_traffic[best_peer] += traffic_in + traffic_out
            total_traffic_in += traffic_in
            total_traffic_out += traffic_out

            if traffic_out == 0.0:
                total_storage_saved += (local_chunk_count + direct_chunk_count) * CHUNK_MB

            for helper in selected_helpers:
                contribution_count[helper] += 1
                contributor_traffic[helper] += missing_chunk_count * CHUNK_MB

            for src_peer in other_element_sources:
                contributor_traffic[src_peer] += CHUNK_MB

            # STEP 5: build chunk-level job
            plans = build_chunk_repair_plans(
                repair_peer=best_peer,
                selected_helpers=[h for h in selected_helpers if h != best_peer],
                other_element_sources=other_element_sources,
                local_chunk_count=local_chunk_count,
                missing_chunk_count=missing_chunk_count,
                output_target_peer=output_target_peer,
            )

            shard_jobs.append(
                ShardRepairJob(
                    job_id=f"{failed_peer}:{shard.index}",
                    plans=plans,
                    metadata={"repair_peer": best_peer},
                )
            )

        completion_times, _ = simulate_parallel_shard_jobs(
            jobs=shard_jobs,
            bandwidth_matrix=state.bandwidth_matrix,
            incoming_bandwidths=state.incoming_bandwidths,
            outgoing_bandwidths=state.outgoing_bandwidths,
        )

        total_repair_time = max(completion_times.values()) if completion_times else 0.0

        return _build_result(
            failed_peer=failed_peer,
            target_traffic=target_traffic,
            total_traffic_in=total_traffic_in,
            total_traffic_out=total_traffic_out,
            total_storage_saved=total_storage_saved,
            total_repair_time=total_repair_time,
            contribution_count=contribution_count,
            contributor_traffic=contributor_traffic,
        )


class SimAwareSystemLoadBalancedStrategy(RepairStrategy):
    def run(self, state: SystemState, failed_peer: str, n: int, k: int) -> RepairResult:
        print("In Global Balance Load !!!")
        stripe_to_peers = build_stripe_to_peers(state.peers)
        peer_list = sorted(state.peers.keys())

        target_traffic = defaultdict(float)
        total_storage_saved = 0.0
        total_traffic_in = 0.0
        total_traffic_out = 0.0

        contribution_count = defaultdict(int)
        contributor_traffic = defaultdict(float)

        committed_jobs: List[ShardRepairJob] = []

        sorted_shards = sorted(state.peers[failed_peer], key=lambda s: s.index)

        def get_top_k_candidates(shard, target_traffic_map):
            overlap_count = defaultdict(int)

            for el in shard.elements:
                for p in state.element_to_peers.get(el, set()):
                    if p != failed_peer:
                        overlap_count[p] += 1

            if overlap_count:
                ranked = sorted(
                    overlap_count.items(),
                    key=lambda x: (-x[1], target_traffic_map[x[0]], x[0])
                )
                return [p for p, _ in ranked[:k]]

            fallback_candidates = [p for p in state.peers if p != failed_peer]
            return sorted(
                fallback_candidates,
                key=lambda x: (target_traffic_map[x], x)
            )[:k]

        def build_candidate_job(shard, candidate_peer):
            shard_chunk_count = get_shard_chunk_count(shard)
            if shard_chunk_count == 0 or shard.stripe is None:
                return None

            candidate_elements = state.peer_elements.get(candidate_peer, set())

            local_chunk_count = 0
            direct_chunk_count = 0
            other_element_sources = []

            for el in shard.elements:
                if el in candidate_elements:
                    local_chunk_count += 1
                else:
                    candidate_sources = [
                        p for p in state.element_to_peers.get(el, set())
                        if p != failed_peer and p != candidate_peer
                    ]
                    if candidate_sources:
                        source_peer = max(
                            candidate_sources,
                            key=lambda p: state.bandwidth_matrix.get((p, candidate_peer), 0.0)
                        )
                        direct_chunk_count += 1
                        other_element_sources.append(source_peer)

            missing_chunk_count = max(0, shard_chunk_count - local_chunk_count - direct_chunk_count)

            eligible_helpers = stripe_to_peers[shard.stripe] - {failed_peer}
            if len(eligible_helpers) < n:
                return None

            selected_helpers = _select_best_helpers(
                eligible_helpers=eligible_helpers,
                repair_peer=candidate_peer,
                n=n,
                state=state,
            )

            helper_count = len(selected_helpers)

            traffic_in = (
                missing_chunk_count * helper_count * CHUNK_MB
                + direct_chunk_count * CHUNK_MB
            )

            output_target_peer = None
            traffic_out = 0.0
            if candidate_peer in stripe_to_peers[shard.stripe]:
                outside_peers = set(peer_list) - stripe_to_peers[shard.stripe]
                if outside_peers:
                    output_target_peer = max(
                        outside_peers,
                        key=lambda p: state.bandwidth_matrix.get((candidate_peer, p), 0.0)
                    )
                    traffic_out = shard_chunk_count * CHUNK_MB

            storage_saved = 0.0
            if traffic_out == 0.0:
                storage_saved = (local_chunk_count + direct_chunk_count) * CHUNK_MB

            plans = build_chunk_repair_plans(
                repair_peer=candidate_peer,
                selected_helpers=[h for h in selected_helpers if h != candidate_peer],
                other_element_sources=other_element_sources,
                local_chunk_count=local_chunk_count,
                missing_chunk_count=missing_chunk_count,
                output_target_peer=output_target_peer,
            )

            job = ShardRepairJob(
                job_id=f"{failed_peer}:{shard.index}",
                plans=plans,
                metadata={"repair_peer": candidate_peer},
            )

            return {
                "job": job,
                "candidate_peer": candidate_peer,
                "selected_helpers": selected_helpers,
                "other_element_sources": other_element_sources,
                "local_chunk_count": local_chunk_count,
                "direct_chunk_count": direct_chunk_count,
                "missing_chunk_count": missing_chunk_count,
                "traffic_in": traffic_in,
                "traffic_out": traffic_out,
                "storage_saved": storage_saved,
            }

        for shard in sorted_shards:
            if not shard.elements or shard.stripe is None:
                continue

            candidate_peers = get_top_k_candidates(shard, target_traffic)
            if not candidate_peers:
                continue

            best_choice = None
            best_completion_time = float("inf")

            for candidate_peer in candidate_peers:
                candidate = build_candidate_job(shard, candidate_peer)
                if candidate is None:
                    continue

                tmp_jobs = copy.deepcopy(committed_jobs)
                tmp_jobs.append(copy.deepcopy(candidate["job"]))

                completion_times, _ = simulate_parallel_shard_jobs(
                    jobs=tmp_jobs,
                    bandwidth_matrix=state.bandwidth_matrix,
                    incoming_bandwidths=state.incoming_bandwidths,
                    outgoing_bandwidths=state.outgoing_bandwidths,
                )

                candidate_completion = completion_times.get(candidate["job"].job_id, float("inf"))
                if candidate_completion < best_completion_time:
                    best_completion_time = candidate_completion
                    best_choice = candidate

            if best_choice is None:
                continue

            committed_jobs.append(best_choice["job"])

            selected_peer = best_choice["candidate_peer"]
            target_traffic[selected_peer] += best_choice["traffic_in"] + best_choice["traffic_out"]
            total_traffic_in += best_choice["traffic_in"]
            total_traffic_out += best_choice["traffic_out"]
            total_storage_saved += best_choice["storage_saved"]

            for helper in best_choice["selected_helpers"]:
                contribution_count[helper] += 1
                contributor_traffic[helper] += best_choice["missing_chunk_count"] * CHUNK_MB

            for src_peer in best_choice["other_element_sources"]:
                contributor_traffic[src_peer] += CHUNK_MB

        completion_times, _ = simulate_parallel_shard_jobs(
            jobs=committed_jobs,
            bandwidth_matrix=state.bandwidth_matrix,
            incoming_bandwidths=state.incoming_bandwidths,
            outgoing_bandwidths=state.outgoing_bandwidths,
        )

        total_repair_time = max(completion_times.values()) if completion_times else 0.0

        return _build_result(
            failed_peer=failed_peer,
            target_traffic=target_traffic,
            total_traffic_in=total_traffic_in,
            total_traffic_out=total_traffic_out,
            total_storage_saved=total_storage_saved,
            total_repair_time=total_repair_time,
            contribution_count=contribution_count,
            contributor_traffic=contributor_traffic,
        )



    def _best_similarity_peer_for_shard(state: SystemState, failed_peer: str, shard):
        best_peer = None
        best_matches = set()

        for p in sorted(state.peers.keys()):
            if p == failed_peer:
                continue
            peer_elements = state.peer_elements.get(p, set())
            matches = shard.elements & peer_elements

            if (
                    best_peer is None
                    or len(matches) > len(best_matches)
                    or (len(matches) == len(best_matches) and p < best_peer)
            ):
                best_peer = p
                best_matches = matches

        return best_peer, best_matches





def _best_similarity_peer_for_shard(state: SystemState, failed_peer: str, shard):
    best_peer = None
    best_matches = set()

    for p in sorted(state.peers.keys()):
        if p == failed_peer:
            continue
        peer_elements = state.peer_elements.get(p, set())
        matches = shard.elements & peer_elements

        if (
            best_peer is None
            or len(matches) > len(best_matches)
            or (len(matches) == len(best_matches) and p < best_peer)
        ):
            best_peer = p
            best_matches = matches

    return best_peer, best_matches


class SimilarityInterferenceBalancedStrategy(RepairStrategy):
    def run(self, state: SystemState, failed_peer: str, n: int, k: int) -> RepairResult:
        print("In Similarity Interference Balanced !!!")

        stripe_to_peers = build_stripe_to_peers(state.peers)
        peer_list = sorted(state.peers.keys())

        target_traffic = defaultdict(float)
        total_storage_saved = 0.0
        total_traffic_in = 0.0
        total_traffic_out = 0.0

        contribution_count = defaultdict(int)
        contributor_traffic = defaultdict(float)

        shard_jobs: List[ShardRepairJob] = []

        failed_shards = sorted(
            [s for s in state.peers[failed_peer] if s.elements and s.stripe is not None],
            key=lambda s: s.index,
        )
        if not failed_shards:
            return _build_result(
                failed_peer=failed_peer,
                target_traffic=defaultdict(float),
                total_traffic_in=0.0,
                total_traffic_out=0.0,
                total_storage_saved=0.0,
                total_repair_time=0.0,
                contribution_count=defaultdict(int),
                contributor_traffic=defaultdict(float),
            )

        # STEP 1: build shard similarity metadata
        shards_sim: List[SimilarityShardSim] = []
        shard_key_to_sim = {}

        for shard in failed_shards:
            total_cids = get_shard_chunk_count(shard)
            if total_cids == 0:
                continue

            preferred_peer, matches = _best_similarity_peer_for_shard(
                state=state,
                failed_peer=failed_peer,
                shard=shard,
            )
            if preferred_peer is None:
                continue

            sim = SimilarityShardSim(
                shard=shard,
                preferred_peer=preferred_peer,
                matches=set(matches),
                similarity_local=len(matches),
                total_cids=total_cids,
            )
            shards_sim.append(sim)
            shard_key_to_sim[shard.index] = sim

        # STEP 2: sort by match percentage descending
        shards_sim.sort(
            key=lambda s: (
                -(s.similarity_local / s.total_cids if s.total_cids else 0.0),
                -s.similarity_local,
                s.shard.index,
            )
        )

        # STEP 3: initial placement (at most one shard initially per preferred peer)
        peer_load = {p: 0 for p in peer_list if p != failed_peer}
        to_assign = defaultdict(list)
        assigned = set()

        for sim in shards_sim:
            if peer_load[sim.preferred_peer] == 0:
                to_assign[sim.preferred_peer].append(sim)
                assigned.add(sim.shard.index)
                peer_load[sim.preferred_peer] += sim.total_cids - sim.similarity_local

        # STEP 4: assign remaining shards using score = missing + load + interference
        unassigned = [sim for sim in shards_sim if sim.shard.index not in assigned]

        for sim in unassigned:
            best_peer = None
            best_score = float("inf")

            for p in peer_load.keys():
                if p == sim.preferred_peer:
                    simm = sim.similarity_local
                    missing = sim.total_cids - simm
                else:
                    simm = 0
                    missing = sim.total_cids

                load = peer_load[p]

                interference = 0
                for assigned_sim in to_assign[p]:
                    interference += min(
                        sim.total_cids - sim.similarity_local,
                        assigned_sim.total_cids - assigned_sim.similarity_local,
                    )

                score = missing + load + interference

                if p == sim.preferred_peer:
                    k_assigned = len(to_assign[p])
                    sim_ratio = simm / sim.total_cids if sim.total_cids else 0.0
                    threshold = k_assigned / (k_assigned + 1) if (k_assigned + 1) > 0 else 0.0
                    if sim_ratio > threshold:
                        score -= sim.total_cids / 2

                if (
                    best_peer is None
                    or score < best_score
                    or (score == best_score and p < best_peer)
                ):
                    best_peer = p
                    best_score = score

            if best_peer is None:
                continue

            to_assign[best_peer].append(sim)
            assigned.add(sim.shard.index)

            if best_peer == sim.preferred_peer:
                peer_load[best_peer] += sim.total_cids - sim.similarity_local
            else:
                peer_load[best_peer] += sim.total_cids

        # STEP 5: convert assignments into actual repair jobs
        for repair_peer, assigned_sims in to_assign.items():
            for sim in assigned_sims:
                shard = sim.shard
                shard_size = sim.total_cids
                repair_peer_elements = state.peer_elements.get(repair_peer, set())

                local_chunk_count = 0
                direct_chunk_count = 0
                other_element_sources = []

                for el in shard.elements:
                    if el in repair_peer_elements:
                        local_chunk_count += 1
                    else:
                        candidate_sources = [
                            p for p in state.element_to_peers.get(el, set())
                            if p != failed_peer and p != repair_peer
                        ]
                        if candidate_sources:
                            source_peer = max(
                                candidate_sources,
                                key=lambda p: state.bandwidth_matrix.get((p, repair_peer), 0.0)
                            )
                            direct_chunk_count += 1
                            other_element_sources.append(source_peer)

                missing_chunk_count = max(
                    0,
                    shard_size - local_chunk_count - direct_chunk_count
                )

                eligible_helpers = stripe_to_peers.get(shard.stripe, set()) - {failed_peer}
                if len(eligible_helpers) < n:
                    continue

                selected_helpers = _select_best_helpers(
                    eligible_helpers=eligible_helpers,
                    repair_peer=repair_peer,
                    n=n,
                    state=state,
                )

                helper_count = len(selected_helpers)

                traffic_in = (
                    missing_chunk_count * helper_count * CHUNK_MB
                    + direct_chunk_count * CHUNK_MB
                )

                output_target_peer = None
                traffic_out = 0.0
                if repair_peer in stripe_to_peers.get(shard.stripe, set()):
                    outside_peers = set(peer_list) - stripe_to_peers[shard.stripe]
                    if outside_peers:
                        output_target_peer = max(
                            outside_peers,
                            key=lambda p: state.bandwidth_matrix.get((repair_peer, p), 0.0)
                        )
                        traffic_out = shard_size * CHUNK_MB

                target_traffic[repair_peer] += traffic_in + traffic_out
                total_traffic_in += traffic_in
                total_traffic_out += traffic_out

                if traffic_out == 0.0:
                    total_storage_saved += (local_chunk_count + direct_chunk_count) * CHUNK_MB

                for helper in selected_helpers:
                    contribution_count[helper] += 1
                    contributor_traffic[helper] += missing_chunk_count * CHUNK_MB

                for src_peer in other_element_sources:
                    contributor_traffic[src_peer] += CHUNK_MB

                plans = build_chunk_repair_plans(
                    repair_peer=repair_peer,
                    selected_helpers=[h for h in selected_helpers if h != repair_peer],
                    other_element_sources=other_element_sources,
                    local_chunk_count=local_chunk_count,
                    missing_chunk_count=missing_chunk_count,
                    output_target_peer=output_target_peer,
                )

                shard_jobs.append(
                    ShardRepairJob(
                        job_id=f"{failed_peer}:{shard.index}",
                        plans=plans,
                        metadata={"repair_peer": repair_peer},
                    )
                )

        completion_times, _ = simulate_parallel_shard_jobs(
            jobs=shard_jobs,
            bandwidth_matrix=state.bandwidth_matrix,
            incoming_bandwidths=state.incoming_bandwidths,
            outgoing_bandwidths=state.outgoing_bandwidths,
        )

        total_repair_time = max(completion_times.values()) if completion_times else 0.0

        return _build_result(
            failed_peer=failed_peer,
            target_traffic=target_traffic,
            total_traffic_in=total_traffic_in,
            total_traffic_out=total_traffic_out,
            total_storage_saved=total_storage_saved,
            total_repair_time=total_repair_time,
            contribution_count=contribution_count,
            contributor_traffic=contributor_traffic,
        )



def _similarity_count_on_peer(state: SystemState, shard, peer: str) -> int:
    peer_elements = state.peer_elements.get(peer, set())
    return len(shard.elements & peer_elements)


# This is for the load balance without taking into consideration the parallelism .. so it depends on the number of chunks only
class GlobalSimilarityMinMaxLoadStrategy(RepairStrategy):
    def run(self, state: SystemState, failed_peer: str, n: int, k: int) -> RepairResult:
        print("In Global Similarity Min-Max Load !!!")

        stripe_to_peers = build_stripe_to_peers(state.peers)
        peer_list = sorted(state.peers.keys())

        target_traffic = defaultdict(float)
        total_storage_saved = 0.0
        total_traffic_in = 0.0
        total_traffic_out = 0.0

        contribution_count = defaultdict(int)
        contributor_traffic = defaultdict(float)

        shard_jobs: List[ShardRepairJob] = []

        failed_shards = sorted(
            [s for s in state.peers[failed_peer] if s.elements and s.stripe is not None],
            key=lambda s: s.index,
        )
        if not failed_shards:
            return _build_result(
                failed_peer=failed_peer,
                target_traffic=defaultdict(float),
                total_traffic_in=0.0,
                total_traffic_out=0.0,
                total_storage_saved=0.0,
                total_repair_time=0.0,
                contribution_count=defaultdict(int),
                contributor_traffic=defaultdict(float),
            )

        candidate_peers = [p for p in peer_list if p != failed_peer]
        if not candidate_peers:
            return _build_result(
                failed_peer=failed_peer,
                target_traffic=defaultdict(float),
                total_traffic_in=0.0,
                total_traffic_out=0.0,
                total_storage_saved=0.0,
                total_repair_time=0.0,
                contribution_count=defaultdict(int),
                contributor_traffic=defaultdict(float),
            )

        # ------------------------------------------------------------
        # PHASE 1: Global assignment using similarity-derived load only
        # cost(shard, peer) = total_chunks - similar_chunks_on_peer
        # objective: minimize max peer load, then spread, then local cost
        # ------------------------------------------------------------
        peer_load = {p: 0 for p in candidate_peers}
        to_assign = defaultdict(list)
        remaining_shards = failed_shards[:]

        while remaining_shards:
            best_choice = None
            best_key = None

            for shard in remaining_shards:
                shard_size = get_shard_chunk_count(shard)
                if shard_size == 0:
                    continue

                for p in candidate_peers:
                    sim_count = _similarity_count_on_peer(state, shard, p)
                    missing_cost = shard_size - sim_count

                    hypothetical_load = dict(peer_load)
                    hypothetical_load[p] += missing_cost

                    max_load = max(hypothetical_load.values()) if hypothetical_load else 0
                    min_load = min(hypothetical_load.values()) if hypothetical_load else 0
                    spread = max_load - min_load

                    # Min-Max objective:
                    # 1) smallest resulting max load
                    # 2) smallest spread
                    # 3) smallest local missing cost
                    # 4) highest similarity
                    # 5) lexicographic tie-break
                    key = (
                        max_load,
                        spread,
                        missing_cost,
                        -sim_count,
                        p,
                        shard.index,
                    )

                    if best_key is None or key < best_key:
                        best_key = key
                        best_choice = (shard, p, shard_size, sim_count, missing_cost)

            if best_choice is None:
                break

            chosen_shard, chosen_peer, shard_size, sim_count, missing_cost = best_choice
            to_assign[chosen_peer].append(chosen_shard)
            peer_load[chosen_peer] += missing_cost
            remaining_shards.remove(chosen_shard)

        # ------------------------------------------------------------
        # PHASE 2: Convert fixed assignments into actual repair jobs
        # ------------------------------------------------------------
        for repair_peer, assigned_shards in to_assign.items():
            for shard in assigned_shards:
                shard_size = get_shard_chunk_count(shard)
                if shard_size == 0:
                    continue

                repair_peer_elements = state.peer_elements.get(repair_peer, set())

                local_chunk_count = 0
                direct_chunk_count = 0
                other_element_sources = []

                for el in shard.elements:
                    if el in repair_peer_elements:
                        local_chunk_count += 1
                    else:
                        candidate_sources = [
                            p for p in state.element_to_peers.get(el, set())
                            if p != failed_peer and p != repair_peer
                        ]
                        if candidate_sources:
                            source_peer = max(
                                candidate_sources,
                                key=lambda p: state.bandwidth_matrix.get((p, repair_peer), 0.0)
                            )
                            direct_chunk_count += 1
                            other_element_sources.append(source_peer)

                missing_chunk_count = max(
                    0,
                    shard_size - local_chunk_count - direct_chunk_count
                )

                eligible_helpers = stripe_to_peers.get(shard.stripe, set()) - {failed_peer}
                if len(eligible_helpers) < n:
                    continue

                selected_helpers = _select_best_helpers(
                    eligible_helpers=eligible_helpers,
                    repair_peer=repair_peer,
                    n=n,
                    state=state,
                )

                helper_count = len(selected_helpers)

                traffic_in = (
                    missing_chunk_count * helper_count * CHUNK_MB
                    + direct_chunk_count * CHUNK_MB
                )

                output_target_peer = None
                traffic_out = 0.0
                if repair_peer in stripe_to_peers.get(shard.stripe, set()):
                    outside_peers = set(peer_list) - stripe_to_peers[shard.stripe]
                    if outside_peers:
                        output_target_peer = max(
                            outside_peers,
                            key=lambda p: state.bandwidth_matrix.get((repair_peer, p), 0.0)
                        )
                        traffic_out = shard_size * CHUNK_MB

                target_traffic[repair_peer] += traffic_in + traffic_out
                total_traffic_in += traffic_in
                total_traffic_out += traffic_out

                if traffic_out == 0.0:
                    total_storage_saved += (local_chunk_count + direct_chunk_count) * CHUNK_MB

                for helper in selected_helpers:
                    contribution_count[helper] += 1
                    contributor_traffic[helper] += missing_chunk_count * CHUNK_MB

                for src_peer in other_element_sources:
                    contributor_traffic[src_peer] += CHUNK_MB

                plans = build_chunk_repair_plans(
                    repair_peer=repair_peer,
                    selected_helpers=[h for h in selected_helpers if h != repair_peer],
                    other_element_sources=other_element_sources,
                    local_chunk_count=local_chunk_count,
                    missing_chunk_count=missing_chunk_count,
                    output_target_peer=output_target_peer,
                )

                shard_jobs.append(
                    ShardRepairJob(
                        job_id=f"{failed_peer}:{shard.index}",
                        plans=plans,
                        metadata={"repair_peer": repair_peer},
                    )
                )

        completion_times, _ = simulate_parallel_shard_jobs(
            jobs=shard_jobs,
            bandwidth_matrix=state.bandwidth_matrix,
            incoming_bandwidths=state.incoming_bandwidths,
            outgoing_bandwidths=state.outgoing_bandwidths,
        )

        total_repair_time = max(completion_times.values()) if completion_times else 0.0

        return _build_result(
            failed_peer=failed_peer,
            target_traffic=target_traffic,
            total_traffic_in=total_traffic_in,
            total_traffic_out=total_traffic_out,
            total_storage_saved=total_storage_saved,
            total_repair_time=total_repair_time,
            contribution_count=contribution_count,
            contributor_traffic=contributor_traffic,
        )


# This does not take into consideration interference
class GlobalMinMaxParallelSimilarityStrategy(RepairStrategy):
    def run(self, state: SystemState, failed_peer: str, n: int, k: int) -> RepairResult:
        print("In Global Min-Max Parallel Similarity Strategy !!!")

        stripe_to_peers = build_stripe_to_peers(state.peers)
        peer_list = sorted(state.peers.keys())

        # Parallel-load model:
        # load(peer) = max missing chunks among shards assigned to that peer
        peer_max_load = {p: 0 for p in peer_list if p != failed_peer}

        target_traffic = defaultdict(float)
        total_storage_saved = 0.0
        total_traffic_in = 0.0
        total_traffic_out = 0.0

        contribution_count = defaultdict(int)
        contributor_traffic = defaultdict(float)

        shard_jobs: List[ShardRepairJob] = []

        remaining_shards = [
            s for s in state.peers[failed_peer]
            if s.elements and s.stripe is not None
        ]

        if not remaining_shards:
            return _build_result(
                failed_peer=failed_peer,
                target_traffic=defaultdict(float),
                total_traffic_in=0.0,
                total_traffic_out=0.0,
                total_storage_saved=0.0,
                total_repair_time=0.0,
                contribution_count=defaultdict(int),
                contributor_traffic=defaultdict(float),
            )

        # Keep explicit assignments for later repair-job construction
        assigned_pairs = []  # list of (shard, repair_peer, missing_chunk_count, overlap)

        while remaining_shards:
            best_choice = None
            best_key = None

            # GLOBAL choice:
            # try every (remaining shard, candidate peer) pair
            for shard in remaining_shards:
                shard_size = get_shard_chunk_count(shard)
                if shard_size == 0:
                    continue

                for p in peer_max_load:
                    overlap = len(shard.elements & state.peer_elements.get(p, set()))
                    missing = shard_size - overlap

                    hypothetical_loads = dict(peer_max_load)
                    hypothetical_loads[p] = max(hypothetical_loads[p], missing)

                    global_max_load = max(hypothetical_loads.values()) if hypothetical_loads else 0
                    global_min_load = min(hypothetical_loads.values()) if hypothetical_loads else 0
                    spread = global_max_load - global_min_load

                    # Lexicographic objective:
                    # 1) minimize global max load
                    # 2) minimize spread
                    # 3) minimize local missing cost
                    # 4) maximize overlap
                    # 5) deterministic tie-breaks
                    key = (
                        global_max_load,
                        spread,
                        missing,
                        -overlap,
                        p,
                        shard.index,
                    )

                    if best_key is None or key < best_key:
                        best_key = key
                        best_choice = (shard, p, missing, overlap)

            if best_choice is None:
                break

            chosen_shard, repair_peer, missing_chunk_count, overlap = best_choice

            peer_max_load[repair_peer] = max(peer_max_load[repair_peer], missing_chunk_count)
            assigned_pairs.append((chosen_shard, repair_peer, missing_chunk_count, overlap))
            remaining_shards.remove(chosen_shard)

        # ------------------------------------------------------------
        # Build actual repair jobs using the chosen global assignment
        # ------------------------------------------------------------
        for shard, repair_peer, missing_chunk_count, overlap in assigned_pairs:
            shard_size = get_shard_chunk_count(shard)
            if shard_size == 0:
                continue

            eligible_helpers = stripe_to_peers.get(shard.stripe, set()) - {failed_peer}
            if len(eligible_helpers) < n:
                continue

            selected_helpers = _select_best_helpers(
                eligible_helpers=eligible_helpers,
                repair_peer=repair_peer,
                n=n,
                state=state,
            )

            for h in selected_helpers:
                contribution_count[h] += 1
                contributor_traffic[h] += missing_chunk_count * CHUNK_MB

            traffic_in = missing_chunk_count * len(selected_helpers) * CHUNK_MB

            output_target_peer = None
            traffic_out = 0.0
            if repair_peer in stripe_to_peers[shard.stripe]:
                outside_peers = set(peer_list) - stripe_to_peers[shard.stripe]
                if outside_peers:
                    output_target_peer = max(
                        outside_peers,
                        key=lambda x: state.bandwidth_matrix.get((repair_peer, x), 0.0)
                    )
                    traffic_out = shard_size * CHUNK_MB

            target_traffic[repair_peer] += traffic_in + traffic_out
            total_traffic_in += traffic_in
            total_traffic_out += traffic_out

            if traffic_out == 0.0:
                total_storage_saved += overlap * CHUNK_MB

            plans = build_chunk_repair_plans(
                repair_peer=repair_peer,
                selected_helpers=[h for h in selected_helpers if h != repair_peer],
                other_element_sources=[],
                local_chunk_count=overlap,
                missing_chunk_count=missing_chunk_count,
                output_target_peer=output_target_peer,
            )

            shard_jobs.append(
                ShardRepairJob(
                    job_id=f"{failed_peer}:{shard.index}",
                    plans=plans,
                    metadata={"repair_peer": repair_peer},
                )
            )

        completion_times, _ = simulate_parallel_shard_jobs(
            jobs=shard_jobs,
            bandwidth_matrix=state.bandwidth_matrix,
            incoming_bandwidths=state.incoming_bandwidths,
            outgoing_bandwidths=state.outgoing_bandwidths,
        )

        total_repair_time = max(completion_times.values()) if completion_times else 0.0

        return _build_result(
            failed_peer=failed_peer,
            target_traffic=target_traffic,
            total_traffic_in=total_traffic_in,
            total_traffic_out=total_traffic_out,
            total_storage_saved=total_storage_saved,
            total_repair_time=total_repair_time,
            contribution_count=contribution_count,
            contributor_traffic=contributor_traffic,
        )

def _estimate_board_time_for_shard_on_peer(
    state: SystemState,
    shard,
    repair_peer: str,
    failed_peer: str,
    n: int,
    stripe_to_peers,
):
    shard_size = get_shard_chunk_count(shard)
    if shard_size == 0 or shard.stripe is None:
        return None

    overlap = len(shard.elements & state.peer_elements.get(repair_peer, set()))
    missing_chunk_count = max(0, shard_size - overlap)

    eligible_helpers = stripe_to_peers.get(shard.stripe, set()) - {failed_peer}
    if len(eligible_helpers) < n:
        return None

    selected_helpers = _select_best_helpers(
        eligible_helpers=eligible_helpers,
        repair_peer=repair_peer,
        n=n,
        state=state,
    )
    if len(selected_helpers) < n:
        return None

    helper_scores = [
        _helper_effective_score(h, repair_peer, state)
        for h in selected_helpers
        if h != repair_peer
    ]
    if not helper_scores:
        return None

    slowest_helper_bw = min(helper_scores)
    if slowest_helper_bw <= 0:
        return None

    estimated_time = (missing_chunk_count * CHUNK_MB) / slowest_helper_bw

    return {
        "repair_peer": repair_peer,
        "overlap": overlap,
        "missing_chunk_count": missing_chunk_count,
        "selected_helpers": selected_helpers,
        "slowest_helper_bw": slowest_helper_bw,
        "estimated_time": estimated_time,
    }


class GlobalExactBoardMinMaxStrategy(RepairStrategy):
    def run(self, state: SystemState, failed_peer: str, n: int, k: int) -> RepairResult:
        print("In Global Exact Board Min-Max Strategy !!!")

        stripe_to_peers = build_stripe_to_peers(state.peers)
        peer_list = sorted(state.peers.keys())
        candidate_peers = [p for p in peer_list if p != failed_peer]

        target_traffic = defaultdict(float)
        total_storage_saved = 0.0
        total_traffic_in = 0.0
        total_traffic_out = 0.0

        contribution_count = defaultdict(int)
        contributor_traffic = defaultdict(float)

        shard_jobs: List[ShardRepairJob] = []

        failed_shards = [
            s for s in state.peers[failed_peer]
            if s.elements and s.stripe is not None
        ]
        if not failed_shards or not candidate_peers:
            return _build_result(
                failed_peer=failed_peer,
                target_traffic=defaultdict(float),
                total_traffic_in=0.0,
                total_traffic_out=0.0,
                total_storage_saved=0.0,
                total_repair_time=0.0,
                contribution_count=defaultdict(int),
                contributor_traffic=defaultdict(float),
            )

        # ------------------------------------------------------------
        # PHASE 1: compute full cost matrix T(shard, peer)
        # ------------------------------------------------------------
        estimates = {}  # estimates[shard.index][peer] = estimate dict
        best_local_time = {}

        for shard in failed_shards:
            estimates[shard.index] = {}
            shard_best_time = float("inf")

            for p in candidate_peers:
                est = _estimate_board_time_for_shard_on_peer(
                    state=state,
                    shard=shard,
                    repair_peer=p,
                    failed_peer=failed_peer,
                    n=n,
                    stripe_to_peers=stripe_to_peers,
                )
                if est is None:
                    continue

                estimates[shard.index][p] = est
                shard_best_time = min(shard_best_time, est["estimated_time"])

            if not estimates[shard.index]:
                # no feasible peer for this shard
                continue

            best_local_time[shard.index] = shard_best_time

        feasible_shards = [s for s in failed_shards if s.index in best_local_time]
        if not feasible_shards:
            return _build_result(
                failed_peer=failed_peer,
                target_traffic=defaultdict(float),
                total_traffic_in=0.0,
                total_traffic_out=0.0,
                total_storage_saved=0.0,
                total_repair_time=0.0,
                contribution_count=defaultdict(int),
                contributor_traffic=defaultdict(float),
            )

        # ------------------------------------------------------------
        # PHASE 2: exact global minimax threshold
        # Since load(peer) = max assigned job time on that peer,
        # optimum threshold is max over shards of their best achievable time.
        # ------------------------------------------------------------
        optimal_threshold = max(best_local_time[s.index] for s in feasible_shards)

        assigned_pairs = []

        for shard in feasible_shards:
            candidates = []
            for p, est in estimates[shard.index].items():
                if est["estimated_time"] <= optimal_threshold + 1e-12:
                    candidates.append((est["estimated_time"], est["missing_chunk_count"], -est["overlap"], p, est))

            if not candidates:
                continue

            candidates.sort(key=lambda x: (x[0], x[1], x[2], x[3]))
            chosen_est = candidates[0][4]
            assigned_pairs.append((shard, chosen_est))

        # ------------------------------------------------------------
        # PHASE 3: build actual repair jobs
        # ------------------------------------------------------------
        for shard, estimate in assigned_pairs:
            repair_peer = estimate["repair_peer"]
            overlap = estimate["overlap"]
            missing_chunk_count = estimate["missing_chunk_count"]
            selected_helpers = estimate["selected_helpers"]

            shard_size = get_shard_chunk_count(shard)
            if shard_size == 0:
                continue

            local_chunk_count = overlap
            other_element_sources = []

            traffic_in = missing_chunk_count * len(selected_helpers) * CHUNK_MB

            output_target_peer = None
            traffic_out = 0.0
            if repair_peer in stripe_to_peers.get(shard.stripe, set()):
                outside_peers = set(peer_list) - stripe_to_peers[shard.stripe]
                if outside_peers:
                    output_target_peer = max(
                        outside_peers,
                        key=lambda p: state.bandwidth_matrix.get((repair_peer, p), 0.0)
                    )
                    traffic_out = shard_size * CHUNK_MB

            target_traffic[repair_peer] += traffic_in + traffic_out
            total_traffic_in += traffic_in
            total_traffic_out += traffic_out

            if traffic_out == 0.0:
                total_storage_saved += local_chunk_count * CHUNK_MB

            for h in selected_helpers:
                contribution_count[h] += 1
                contributor_traffic[h] += missing_chunk_count * CHUNK_MB

            plans = build_chunk_repair_plans(
                repair_peer=repair_peer,
                selected_helpers=[h for h in selected_helpers if h != repair_peer],
                other_element_sources=other_element_sources,
                local_chunk_count=local_chunk_count,
                missing_chunk_count=missing_chunk_count,
                output_target_peer=output_target_peer,
            )

            shard_jobs.append(
                ShardRepairJob(
                    job_id=f"{failed_peer}:{shard.index}",
                    plans=plans,
                    metadata={
                        "repair_peer": repair_peer,
                        "estimated_board_time": estimate["estimated_time"],
                        "slowest_helper_bw": estimate["slowest_helper_bw"],
                        "optimal_threshold": optimal_threshold,
                    },
                )
            )

        completion_times, _ = simulate_parallel_shard_jobs(
            jobs=shard_jobs,
            bandwidth_matrix=state.bandwidth_matrix,
            incoming_bandwidths=state.incoming_bandwidths,
            outgoing_bandwidths=state.outgoing_bandwidths,
        )

        total_repair_time = max(completion_times.values()) if completion_times else 0.0

        return _build_result(
            failed_peer=failed_peer,
            target_traffic=target_traffic,
            total_traffic_in=total_traffic_in,
            total_traffic_out=total_traffic_out,
            total_storage_saved=total_storage_saved,
            total_repair_time=total_repair_time,
            contribution_count=contribution_count,
            contributor_traffic=contributor_traffic,
        )