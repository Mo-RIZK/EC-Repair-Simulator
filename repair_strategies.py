import copy
import random
from abc import ABC, abstractmethod
from collections import defaultdict
from typing import List

from models import RepairResult, SystemState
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