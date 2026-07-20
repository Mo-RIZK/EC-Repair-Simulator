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


from dataclasses import dataclass
from typing import Any, Dict, List, Optional


@dataclass(slots=True)
class DynamicJob:
    job_id: str
    repair_peer: str
    steps: List[Any]
    metadata: Dict[str, Any]


@dataclass(slots=True)
class CandidateCost:
    local_chunk_count: int
    direct_chunk_count: int
    missing_chunk_count: int
    incoming_chunk_count: int
    other_element_sources: List[str]


@dataclass(slots=True)
class CandidateCost_old:
    local_chunk_count: int
    direct_chunk_count: int
    missing_chunk_count: int
    incoming_chunk_count: int
    other_element_sources: List[str]
    selected_helpers: List[str]


def _peer_storage_before_chunks(
    state: SystemState,
    failed_peer: str = None,
):
    peer_storage = {}

    for peer in sorted(state.peers.keys()):
        unique_chunks = set()

        for shard in state.peers[peer]:
            unique_chunks.update(shard.elements)

        peer_storage[peer] = len(unique_chunks)

    return peer_storage


def _peer_storage_after_chunks(
    state: SystemState,
    failed_peer: str,
    repaired_assignments,
):
    peer_elements = {}

    # Build the unique data already stored on every surviving peer
    for peer in sorted(state.peers.keys()):
        if peer == failed_peer:
            continue

        unique_chunks = set()

        for shard in state.peers[peer]:
            unique_chunks.update(shard.elements)

        peer_elements[peer] = unique_chunks

    # Store the repaired shards
    for shard, final_peer in repaired_assignments:
        peer_elements.setdefault(final_peer, set())
        peer_elements[final_peer].update(shard.elements)

    return {
        peer: len(elements)
        for peer, elements in peer_elements.items()
    }

def _peer_storage_csv(peer_storage_chunks):
    return ",".join(
        str(peer_storage_chunks[p])
        for p in sorted(peer_storage_chunks.keys())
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
    total_network_traffic: float = None,
    storage_before_repair: float = 0.0,
    storage_after_repair: float = 0.0,
    storage_saved_after_repair: float = 0.0,
    shard_download_times: str = "",
    shard_send_times: str = "",
    peer_storage_before: str = "",
    peer_storage_after: str = "",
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
    total_traffic = (
        total_network_traffic
        if total_network_traffic is not None
        else sum(target_traffic.values())
    )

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
        storage_before_repair=storage_before_repair,
        storage_after_repair=storage_after_repair,
        storage_saved_after_repair=storage_saved_after_repair,
        shard_download_times=shard_download_times,
        shard_send_times=shard_send_times,
        peer_storage_before=peer_storage_before,
        peer_storage_after=peer_storage_after,
    )


def _build_peer_storage_chunks(state: SystemState, failed_peer: str):
    return {
        peer: sum(get_shard_chunk_count(shard) for shard in shards)
        for peer, shards in state.peers.items()
        if peer != failed_peer
    }


def _copy_current_stripe_to_peers_without_failed(stripe_to_peers, failed_peer: str):
    current = {
        stripe: set(peers)
        for stripe, peers in stripe_to_peers.items()
    }

    for peers in current.values():
        peers.discard(failed_peer)

    return current


def _choose_most_free_space_peer_without_same_stripe(
    peer_storage_chunks,
    current_stripe_to_peers,
    shard,
    failed_peer: str,
):
    same_stripe_peers = set(current_stripe_to_peers.get(shard.stripe, set()))
    forbidden = same_stripe_peers | {failed_peer}

    candidates = [
        peer
        for peer in peer_storage_chunks
        if peer not in forbidden
    ]

    if not candidates:
        return None

    return min(
        candidates,
        key=lambda peer: (peer_storage_chunks[peer], peer)
    )


def _register_repaired_shard_placement(
    peer_storage_chunks,
    current_stripe_to_peers,
    shard,
    final_peer: str,
):
    shard_size = get_shard_chunk_count(shard)

    peer_storage_chunks[final_peer] += shard_size

    if shard.stripe is not None:
        current_stripe_to_peers.setdefault(shard.stripe, set()).add(final_peer)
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

def _real_chunks(elements):
    return {
        el for el in elements
        if not str(el).startswith("__PAD_")
    }


def _evaluate_storage_from_peer_elements(peer_elements, chunk_mb: float = CHUNK_MB):
    total_chunks = 0

    for elements in peer_elements.values():
        total_chunks += len(_real_chunks(elements))

    return total_chunks * chunk_mb


def _evaluate_storage_before_repair(state: SystemState):
    return _evaluate_storage_from_peer_elements(state.peer_elements)


def _evaluate_storage_after_repair(
    state: SystemState,
    failed_peer: str,
    repaired_assignments,
):
    peer_elements_after = {
        peer: set(elements)
        for peer, elements in state.peer_elements.items()
        if peer != failed_peer
    }

    for shard, final_peer in repaired_assignments:
        if final_peer not in peer_elements_after:
            peer_elements_after[final_peer] = set()

        peer_elements_after[final_peer].update(_real_chunks(shard.elements))

    return _evaluate_storage_from_peer_elements(peer_elements_after)


def _phase_times_per_shard(jobs: List[ShardRepairJob], completed_transfers):
    download_times = []
    send_times = []

    for job in jobs:
        job_download_transfers = [
            tr for tr in completed_transfers
            if getattr(tr, "job_id", "") == job.job_id
            and getattr(tr, "phase", "") == "download"
        ]

        job_send_transfers = [
            tr for tr in completed_transfers
            if getattr(tr, "job_id", "") == job.job_id
            and getattr(tr, "phase", "") == "send"
        ]

        if job_download_transfers:
            download_start = min(tr.start_time for tr in job_download_transfers)
            download_end = max(tr.end_time for tr in job_download_transfers)
            download_time = download_end - download_start
        else:
            download_time = 0.0

        if job_send_transfers:
            send_start = min(tr.start_time for tr in job_send_transfers)
            send_end = max(tr.end_time for tr in job_send_transfers)
            send_time = send_end - send_start
        else:
            send_time = 0.0

        download_times.append(f"{download_time:.6f}")
        send_times.append(f"{send_time:.6f}")

    return ",".join(download_times), ",".join(send_times)

def _evaluate_dynamic_assignments(
    assigned_jobs: List[DynamicJob],
    state: SystemState,
    failed_peer: str,
    stripe_to_peers,
    peer_list,
    n: int,
) -> RepairResult:
    target_traffic = defaultdict(float)
    total_storage_saved = 0.0
    total_traffic_in = 0.0
    total_traffic_out = 0.0

    contribution_count = defaultdict(int)
    contributor_traffic = defaultdict(float)

    shard_jobs: List[ShardRepairJob] = []
    repaired_assignments = []

    for job in assigned_jobs:
        metadata = job.metadata

        shard = metadata["shard"]
        repair_peer = metadata["repair_peer"]
        final_peer = metadata.get("final_peer", repair_peer)
        relocated = metadata.get("relocated", False)

        shard_size = metadata["shard_size"]
        local_chunk_count = metadata["local_chunk_count"]
        direct_chunk_count = metadata["direct_chunk_count"]
        missing_chunk_count = metadata["missing_chunk_count"]
        other_element_sources = metadata["other_element_sources"]

        repaired_assignments.append((shard, final_peer))

        available_helpers = list(
            stripe_to_peers.get(shard.stripe, set()) - {failed_peer}
        )

        output_target_peer = None
        traffic_out = 0.0

        if relocated and final_peer != repair_peer:
            output_target_peer = final_peer
            traffic_out = shard_size * CHUNK_MB

        traffic_in = (
            direct_chunk_count * CHUNK_MB
            + missing_chunk_count * n * CHUNK_MB
        )

        target_traffic[repair_peer] += traffic_in
        total_traffic_in += traffic_in

        if traffic_out > 0:
            target_traffic[final_peer] += traffic_out
            total_traffic_out += traffic_out
        else:
            total_storage_saved += (
                local_chunk_count + direct_chunk_count
            ) * CHUNK_MB

        plans = build_chunk_repair_plans(
            repair_peer=repair_peer,
            available_helpers=available_helpers,
            n=n,
            state=state,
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
                    "final_peer": final_peer,
                    "relocated": relocated,
                    "local_chunk_count": local_chunk_count,
                    "direct_chunk_count": direct_chunk_count,
                    "missing_chunk_count": missing_chunk_count,
                },
            )
        )

    storage_before = _evaluate_storage_before_repair(state)

    storage_after = _evaluate_storage_after_repair(
        state=state,
        failed_peer=failed_peer,
        repaired_assignments=repaired_assignments,
    )

    storage_saved_after = storage_before - storage_after

    completion_times, completed_transfers = simulate_parallel_shard_jobs(
        jobs=shard_jobs,
        bandwidth_matrix=state.bandwidth_matrix,
        incoming_bandwidths=state.incoming_bandwidths,
        outgoing_bandwidths=state.outgoing_bandwidths,
    )
    shard_download_times, shard_send_times = _phase_times_per_shard(
        jobs=shard_jobs,
        completed_transfers=completed_transfers,
    )

    (
        target_traffic,
        total_traffic_in,
        total_traffic_out,
        contributor_traffic,
        total_network_traffic,
    ) = _traffic_metrics_from_completed_transfers(completed_transfers)

    for tr in completed_transfers:
        contribution_count[tr.src] += 1

    total_repair_time = max(completion_times.values()) if completion_times else 0.0
    peer_storage_before_csv = _peer_storage_csv(
        _peer_storage_before_chunks(
            state=state,
            failed_peer=failed_peer,
        )
    )

    peer_storage_after_csv = _peer_storage_csv(
        _peer_storage_after_chunks(
            state=state,
            failed_peer=failed_peer,
            repaired_assignments=repaired_assignments,
        )
    )
    return _build_result(
        failed_peer=failed_peer,
        target_traffic=target_traffic,
        total_traffic_in=total_traffic_in,
        total_traffic_out=total_traffic_out,
        total_storage_saved=total_storage_saved,
        total_repair_time=total_repair_time,
        contribution_count=contribution_count,
        contributor_traffic=contributor_traffic,
        storage_before_repair=storage_before,
        storage_after_repair=storage_after,
        storage_saved_after_repair=storage_saved_after,
        shard_download_times=shard_download_times,
        shard_send_times=shard_send_times,
        total_network_traffic=total_network_traffic,
        peer_storage_before=peer_storage_before_csv,
        peer_storage_after=peer_storage_after_csv,
    )
def _evaluate_dynamic_assignments_old(
    assigned_jobs: List[DynamicJob],
    state: SystemState,
    failed_peer: str,
    stripe_to_peers,
    peer_list,
) -> RepairResult:
    target_traffic = defaultdict(float)
    total_storage_saved = 0.0
    total_traffic_in = 0.0
    total_traffic_out = 0.0

    contribution_count = defaultdict(int)
    contributor_traffic = defaultdict(float)

    shard_jobs: List[ShardRepairJob] = []
    repaired_assignments = []

    for job in assigned_jobs:
        metadata = job.metadata

        shard = metadata["shard"]
        repair_peer = metadata["repair_peer"]
        final_peer = metadata.get("final_peer", repair_peer)
        relocated = metadata.get("relocated", False)

        shard_size = metadata["shard_size"]
        local_chunk_count = metadata["local_chunk_count"]
        direct_chunk_count = metadata["direct_chunk_count"]
        missing_chunk_count = metadata["missing_chunk_count"]
        other_element_sources = metadata["other_element_sources"]
        selected_helpers = metadata["selected_helpers"]

        repaired_assignments.append((shard, final_peer))

        helper_senders = [
            h for h in selected_helpers
            if h != repair_peer
        ]

        traffic_in = (
            direct_chunk_count * CHUNK_MB
            + missing_chunk_count * len(helper_senders) * CHUNK_MB
        )

        output_target_peer = None
        traffic_out = 0.0

        if relocated and final_peer != repair_peer:
            output_target_peer = final_peer
            traffic_out = shard_size * CHUNK_MB

        target_traffic[repair_peer] += traffic_in
        total_traffic_in += traffic_in

        if traffic_out > 0:
            target_traffic[final_peer] += traffic_out
            total_traffic_out += traffic_out
        else:
            total_storage_saved += (
                local_chunk_count + direct_chunk_count
            ) * CHUNK_MB

        for helper in helper_senders:
            contribution_count[helper] += 1


        plans = build_chunk_repair_plans(
            repair_peer=repair_peer,
            selected_helpers=helper_senders,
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
                    "final_peer": final_peer,
                    "relocated": relocated,
                    "local_chunk_count": local_chunk_count,
                    "direct_chunk_count": direct_chunk_count,
                    "missing_chunk_count": missing_chunk_count,
                    "helper_senders": helper_senders,
                },
            )
        )

    storage_before = _evaluate_storage_before_repair(state)

    storage_after = _evaluate_storage_after_repair(
        state=state,
        failed_peer=failed_peer,
        repaired_assignments=repaired_assignments,
    )

    storage_saved_after = storage_before - storage_after

    completion_times, completed_transfers = simulate_parallel_shard_jobs(
        jobs=shard_jobs,
        bandwidth_matrix=state.bandwidth_matrix,
        incoming_bandwidths=state.incoming_bandwidths,
        outgoing_bandwidths=state.outgoing_bandwidths,
    )

    (
        target_traffic,
        total_traffic_in,
        total_traffic_out,
        contributor_traffic,
        total_network_traffic,
    ) = _traffic_metrics_from_completed_transfers(completed_transfers)

    total_repair_time = max(completion_times.values()) if completion_times else 0.0

    peer_storage_before_csv = _peer_storage_csv(
        _peer_storage_before_chunks(
            state=state,
            failed_peer=failed_peer,
        )
    )

    peer_storage_after_csv = _peer_storage_csv(
        _peer_storage_after_chunks(
            state=state,
            failed_peer=failed_peer,
            repaired_assignments=repaired_assignments,
        )
    )
    return _build_result(
        failed_peer=failed_peer,
        target_traffic=target_traffic,
        total_traffic_in=total_traffic_in,
        total_traffic_out=total_traffic_out,
        total_storage_saved=total_storage_saved,
        total_repair_time=total_repair_time,
        contribution_count=contribution_count,
        contributor_traffic=contributor_traffic,
        storage_before_repair=storage_before,
        storage_after_repair=storage_after,
        storage_saved_after_repair=storage_saved_after,
        total_network_traffic=total_network_traffic,
        peer_storage_before=peer_storage_before_csv,
        peer_storage_after=peer_storage_after_csv,
    )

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
            return _empty_repair_result(failed_peer)

        eligible_repair_peers = [p for p in peer_list if p != failed_peer]
        repair_load = {p: 0 for p in eligible_repair_peers}

        peer_storage_chunks = _build_peer_storage_chunks(
            state=state,
            failed_peer=failed_peer,
        )

        current_stripe_to_peers = _copy_current_stripe_to_peers_without_failed(
            stripe_to_peers=stripe_to_peers,
            failed_peer=failed_peer,
        )

        contribution_count = defaultdict(int)
        contributor_traffic = defaultdict(float)
        target_traffic = defaultdict(float)

        total_storage_saved = 0.0
        total_traffic_in = 0.0
        total_traffic_out = 0.0

        shard_jobs: List[ShardRepairJob] = []
        repaired_assignments = []

        for shard in shards:
            if shard.stripe is None:
                continue

            shard_chunk_count = get_shard_chunk_count(shard)
            if shard_chunk_count == 0:
                continue

            min_load = min(repair_load.values())
            candidate_peers = [
                p for p in eligible_repair_peers
                if repair_load[p] == min_load
            ]

            repair_peer = random.choice(candidate_peers)
            repair_load[repair_peer] += 1

            eligible_helpers = stripe_to_peers.get(shard.stripe, set()) - {failed_peer}
            if len(eligible_helpers) < n:
                continue

            available_helpers = list(eligible_helpers)

            overlap = len(
                shard.elements & state.peer_elements.get(repair_peer, set())
            )

            local_chunk_count = overlap
            direct_chunk_count = 0
            missing_chunk_count = shard_chunk_count - local_chunk_count

            same_stripe_peers = current_stripe_to_peers.get(shard.stripe, set())

            if repair_peer in same_stripe_peers:
                final_peer = _choose_most_free_space_peer_without_same_stripe(
                    peer_storage_chunks=peer_storage_chunks,
                    current_stripe_to_peers=current_stripe_to_peers,
                    shard=shard,
                    failed_peer=failed_peer,
                )

                if final_peer is None:
                    continue

                output_target_peer = final_peer
                relocated = True
                traffic_out = shard_chunk_count * CHUNK_MB
            else:
                final_peer = repair_peer
                output_target_peer = None
                relocated = False
                traffic_out = 0.0

            repaired_assignments.append((shard, final_peer))

            _register_repaired_shard_placement(
                peer_storage_chunks=peer_storage_chunks,
                current_stripe_to_peers=current_stripe_to_peers,
                shard=shard,
                final_peer=final_peer,
            )

            helper_senders_count = n - 1 if repair_peer in eligible_helpers else n
            helper_senders_count = max(0, helper_senders_count)

            traffic_in = missing_chunk_count * helper_senders_count * CHUNK_MB

            target_traffic[repair_peer] += traffic_in
            total_traffic_in += traffic_in

            if traffic_out > 0:
                target_traffic[final_peer] += traffic_out
                total_traffic_out += traffic_out
            else:
                total_storage_saved += local_chunk_count * CHUNK_MB

            plans = build_chunk_repair_plans(
                repair_peer=repair_peer,
                available_helpers=available_helpers,
                n=n,
                state=state,
                other_element_sources=[],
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
                        "final_peer": final_peer,
                        "relocated": relocated,
                    },
                )
            )

        completion_times, completed_transfers = simulate_parallel_shard_jobs(
            jobs=shard_jobs,
            bandwidth_matrix=state.bandwidth_matrix,
            incoming_bandwidths=state.incoming_bandwidths,
            outgoing_bandwidths=state.outgoing_bandwidths,
        )
        shard_download_times, shard_send_times = _phase_times_per_shard(
            jobs=shard_jobs,
            completed_transfers=completed_transfers,
        )
        (
            target_traffic,
            total_traffic_in,
            total_traffic_out,
            contributor_traffic,
            total_network_traffic,
        ) = _traffic_metrics_from_completed_transfers(completed_transfers)

        for tr in completed_transfers:
            contribution_count[tr.src] += 1

        total_repair_time = max(completion_times.values()) if completion_times else 0.0

        storage_before = _evaluate_storage_before_repair(state)

        storage_after = _evaluate_storage_after_repair(
            state=state,
            failed_peer=failed_peer,
            repaired_assignments=repaired_assignments,
        )

        storage_saved_after = storage_before - storage_after
        peer_storage_before_csv = _peer_storage_csv(
            _peer_storage_before_chunks(
                state=state,
                failed_peer=failed_peer,
            )
        )

        peer_storage_after_csv = _peer_storage_csv(
            _peer_storage_after_chunks(
                state=state,
                failed_peer=failed_peer,
                repaired_assignments=repaired_assignments,
            )
        )
        return _build_result(
            failed_peer=failed_peer,
            target_traffic=target_traffic,
            total_traffic_in=total_traffic_in,
            total_traffic_out=total_traffic_out,
            total_storage_saved=total_storage_saved,
            total_repair_time=total_repair_time,
            contribution_count=contribution_count,
            contributor_traffic=contributor_traffic,
            storage_before_repair=storage_before,
            storage_after_repair=storage_after,
            storage_saved_after_repair=storage_saved_after,
            shard_download_times=shard_download_times,
            shard_send_times=shard_send_times,
            total_network_traffic=total_network_traffic,
            peer_storage_before=peer_storage_before_csv,
            peer_storage_after=peer_storage_after_csv,
        )


def _traffic_metrics_from_completed_transfers(completed_transfers):
    target_traffic = defaultdict(float)
    contributor_traffic = defaultdict(float)

    download_traffic = 0.0
    send_traffic = 0.0

    for tr in completed_transfers:
        size = tr.size_mb

        target_traffic[tr.dst] += size

        if getattr(tr, "phase", "") == "download":
            download_traffic += size
            contributor_traffic[tr.src] += size

        elif getattr(tr, "phase", "") == "send":
            send_traffic += size

    total_network_traffic = download_traffic + send_traffic

    return (
        target_traffic,
        download_traffic,
        send_traffic,
        contributor_traffic,
        total_network_traffic,
    )

class SimAwareSystemStrategy_old(RepairStrategy):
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
        repaired_assignments = []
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
            repaired_assignments.append((shard, best_peer))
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

            available_helpers = list(eligible_helpers)
            helper_senders_count = n - 1 if best_peer in eligible_helpers else n
            helper_senders_count = max(0, helper_senders_count)
            helper_senders = [h for h in available_helpers if h != best_peer]

            # STEP 4: traffic accounting
            helper_count = len(helper_senders)

            traffic_in = (
                missing_chunk_count * helper_count * CHUNK_MB
                + direct_chunk_count * CHUNK_MB
            )

            output_target_peer = None
            traffic_out = 0.0
            if best_peer in stripe_to_peers[shard.stripe]:
                outside_peers = set(peer_list) - stripe_to_peers[shard.stripe]
                if outside_peers:
                    output_target_peer = "MFF"
                    traffic_out = shard_size * CHUNK_MB

            target_traffic[best_peer] += traffic_in + traffic_out
            total_traffic_in += traffic_in
            total_traffic_out += traffic_out

            if traffic_out == 0.0:
                total_storage_saved += (local_chunk_count + direct_chunk_count) * CHUNK_MB

            for helper in helper_senders:
                contribution_count[helper] += 1


            # STEP 5: build chunk-level job
            plans = build_chunk_repair_plans(
                repair_peer=best_peer,
                available_helpers=available_helpers,
                n=n,
                state=state,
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

        completion_times, completed_transfers = simulate_parallel_shard_jobs(
            jobs=shard_jobs,
            bandwidth_matrix=state.bandwidth_matrix,
            incoming_bandwidths=state.incoming_bandwidths,
            outgoing_bandwidths=state.outgoing_bandwidths,
        )

        (
            target_traffic,
            total_traffic_in,
            total_traffic_out,
            contributor_traffic,
            total_network_traffic,
        ) = _traffic_metrics_from_completed_transfers(completed_transfers)

        total_repair_time = max(completion_times.values()) if completion_times else 0.0
        storage_before = _evaluate_storage_before_repair(state)

        storage_after = _evaluate_storage_after_repair(
            state=state,
            failed_peer=failed_peer,
            repaired_assignments=repaired_assignments,
        )

        storage_saved_after = storage_before - storage_after
        peer_storage_before_csv = _peer_storage_csv(
            _peer_storage_before_chunks(
                state=state,
                failed_peer=failed_peer,
            )
        )

        peer_storage_after_csv = _peer_storage_csv(
            _peer_storage_after_chunks(
                state=state,
                failed_peer=failed_peer,
                repaired_assignments=repaired_assignments,
            )
        )
        return _build_result(
            failed_peer=failed_peer,
            target_traffic=target_traffic,
            total_traffic_in=total_traffic_in,
            total_traffic_out=total_traffic_out,
            total_storage_saved=total_storage_saved,
            total_repair_time=total_repair_time,
            contribution_count=contribution_count,
            contributor_traffic=contributor_traffic,
            storage_before_repair=storage_before,
            storage_after_repair=storage_after,
            storage_saved_after_repair=storage_saved_after,
            total_network_traffic=total_network_traffic,
            peer_storage_before=peer_storage_before_csv,
            peer_storage_after=peer_storage_after_csv,
        )

class SimAwareSystemStrategy(RepairStrategy):
        def run(self, state: SystemState, failed_peer: str, n: int, k: int) -> RepairResult:
            print("In Sim aware System !!!")

            stripe_to_peers = build_stripe_to_peers(state.peers)
            peer_list = sorted(state.peers.keys())

            peer_storage_chunks = _build_peer_storage_chunks(
                state=state,
                failed_peer=failed_peer,
            )

            current_stripe_to_peers = _copy_current_stripe_to_peers_without_failed(
                stripe_to_peers=stripe_to_peers,
                failed_peer=failed_peer,
            )

            target_traffic = defaultdict(float)
            total_storage_saved = 0.0
            total_traffic_in = 0.0
            total_traffic_out = 0.0

            contribution_count = defaultdict(int)
            contributor_traffic = defaultdict(float)

            shard_jobs: List[ShardRepairJob] = []
            repaired_assignments = []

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

                best_peer, _ = _choose_overlap_then_load_peer(
                    candidate_peers=candidate_peers,
                    shard=shard,
                    state=state,
                    failed_peer=failed_peer,
                    peer_load=peer_load,
                )

                peer_load[best_peer] += 1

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

                eligible_helpers = stripe_to_peers[shard.stripe] - {failed_peer}
                if len(eligible_helpers) < n:
                    continue

                available_helpers = list(eligible_helpers)

                same_stripe_peers = current_stripe_to_peers.get(shard.stripe, set())

                if best_peer in same_stripe_peers:
                    final_peer = _choose_most_free_space_peer_without_same_stripe(
                        peer_storage_chunks=peer_storage_chunks,
                        current_stripe_to_peers=current_stripe_to_peers,
                        shard=shard,
                        failed_peer=failed_peer,
                    )

                    if final_peer is None:
                        continue

                    output_target_peer = final_peer
                    relocated = True
                    traffic_out = shard_size * CHUNK_MB
                else:
                    final_peer = best_peer
                    output_target_peer = None
                    relocated = False
                    traffic_out = 0.0

                repaired_assignments.append((shard, final_peer))

                _register_repaired_shard_placement(
                    peer_storage_chunks=peer_storage_chunks,
                    current_stripe_to_peers=current_stripe_to_peers,
                    shard=shard,
                    final_peer=final_peer,
                )

                helper_senders_count = n - 1 if best_peer in eligible_helpers else n
                helper_senders_count = max(0, helper_senders_count)

                traffic_in = (
                        direct_chunk_count * CHUNK_MB
                        + missing_chunk_count * helper_senders_count * CHUNK_MB
                )

                target_traffic[best_peer] += traffic_in
                total_traffic_in += traffic_in

                if traffic_out > 0:
                    target_traffic[final_peer] += traffic_out
                    total_traffic_out += traffic_out
                else:
                    total_storage_saved += (
                                                   local_chunk_count + direct_chunk_count
                                           ) * CHUNK_MB

                plans = build_chunk_repair_plans(
                    repair_peer=best_peer,
                    available_helpers=available_helpers,
                    n=n,
                    state=state,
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
                            "repair_peer": best_peer,
                            "final_peer": final_peer,
                            "relocated": relocated,
                        },
                    )
                )

            completion_times, completed_transfers = simulate_parallel_shard_jobs(
                jobs=shard_jobs,
                bandwidth_matrix=state.bandwidth_matrix,
                incoming_bandwidths=state.incoming_bandwidths,
                outgoing_bandwidths=state.outgoing_bandwidths,
            )
            shard_download_times, shard_send_times = _phase_times_per_shard(
                jobs=shard_jobs,
                completed_transfers=completed_transfers,
            )
            (
                target_traffic,
                total_traffic_in,
                total_traffic_out,
                contributor_traffic,
                total_network_traffic,
            ) = _traffic_metrics_from_completed_transfers(completed_transfers)

            for tr in completed_transfers:
                contribution_count[tr.src] += 1

            total_repair_time = max(completion_times.values()) if completion_times else 0.0

            storage_before = _evaluate_storage_before_repair(state)

            storage_after = _evaluate_storage_after_repair(
                state=state,
                failed_peer=failed_peer,
                repaired_assignments=repaired_assignments,
            )

            storage_saved_after = storage_before - storage_after
            peer_storage_before_csv = _peer_storage_csv(
                _peer_storage_before_chunks(
                    state=state,
                    failed_peer=failed_peer,
                )
            )

            peer_storage_after_csv = _peer_storage_csv(
                _peer_storage_after_chunks(
                    state=state,
                    failed_peer=failed_peer,
                    repaired_assignments=repaired_assignments,
                )
            )
            return _build_result(
                failed_peer=failed_peer,
                target_traffic=target_traffic,
                total_traffic_in=total_traffic_in,
                total_traffic_out=total_traffic_out,
                total_storage_saved=total_storage_saved,
                total_repair_time=total_repair_time,
                contribution_count=contribution_count,
                contributor_traffic=contributor_traffic,
                storage_before_repair=storage_before,
                storage_after_repair=storage_after,
                storage_saved_after_repair=storage_saved_after,
                shard_download_times=shard_download_times,
                shard_send_times=shard_send_times,
                total_network_traffic=total_network_traffic,
                peer_storage_before=peer_storage_before_csv,
                peer_storage_after=peer_storage_after_csv,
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







def _best_direct_source_for_element(
    state: SystemState,
    element,
    repair_peer: str,
    failed_peer: str,
) -> Optional[str]:
    candidates = [
        p for p in state.element_to_peers.get(element, set())
        if p != failed_peer
        and p != repair_peer
        and state.bandwidth_matrix.get((p, repair_peer), 0.0) > 0
    ]

    if not candidates:
        return None

    return max(
        candidates,
        key=lambda p: (
            state.bandwidth_matrix.get((p, repair_peer), 0.0),
            p,
        ),
    )


def _helper_score_for_scheduling(
    state: SystemState,
    helper: str,
    repair_peer: str,
) -> float:
    link_bw = state.bandwidth_matrix.get((helper, repair_peer), 0.0)
    repair_in = state.incoming_bandwidths.get(repair_peer, 0.0)

    if link_bw <= 0 or repair_in <= 0:
        return 0.0

    return min(link_bw, repair_in)


def _select_greedy_helpers_for_scheduling(
    state: SystemState,
    repair_peer: str,
    remote_helpers,
    needed_remote_helpers: int,
):
    if needed_remote_helpers == 0:
        return []

    scored = []

    for h in sorted(remote_helpers):
        score = _helper_score_for_scheduling(
            state=state,
            helper=h,
            repair_peer=repair_peer,
        )

        if score > 0:
            scored.append((score, h))

    if len(scored) < needed_remote_helpers:
        return None

    scored.sort(key=lambda x: (-x[0], x[1]))
    return [h for _, h in scored[:needed_remote_helpers]]

def _build_candidate_cost_fast(
    state: SystemState,
    failed_peer: str,
    shard,
    repair_peer: str,
    n: int,
    stripe_to_peers,
) -> Optional[CandidateCost]:
    shard_size = get_shard_chunk_count(shard)

    if shard_size == 0 or shard.stripe is None:
        return None

    if state.incoming_bandwidths.get(repair_peer, 0.0) <= 0:
        return None

    repair_peer_elements = state.peer_elements.get(repair_peer, set())

    local_chunk_count = 0
    direct_chunk_count = 0
    missing_chunk_count = 0
    other_element_sources = []

    for el in shard.elements:
        if str(el).startswith("__PAD_"):
            continue

        if el in repair_peer_elements:
            local_chunk_count += 1
            continue

        src = _best_direct_source_for_element(
            state=state,
            element=el,
            repair_peer=repair_peer,
            failed_peer=failed_peer,
        )

        if src is not None:
            direct_chunk_count += 1
            other_element_sources.append(src)
        else:
            missing_chunk_count += 1

    stripe_peers = stripe_to_peers.get(shard.stripe, set())

    repair_peer_local_helper = repair_peer in stripe_peers

    needed_remote_helpers = n - 1 if repair_peer_local_helper else n
    needed_remote_helpers = max(0, needed_remote_helpers)

    remote_helpers = stripe_peers - {failed_peer, repair_peer}

    if missing_chunk_count > 0 and len(remote_helpers) < needed_remote_helpers:
        return None

    incoming_chunk_count = (
        direct_chunk_count
        + missing_chunk_count * needed_remote_helpers
    )

    return CandidateCost(
        local_chunk_count=local_chunk_count,
        direct_chunk_count=direct_chunk_count,
        missing_chunk_count=missing_chunk_count,
        incoming_chunk_count=incoming_chunk_count,
        other_element_sources=other_element_sources,
    )
def _build_candidate_cost_fast_old(
    state: SystemState,
    failed_peer: str,
    shard,
    repair_peer: str,
    n: int,
    stripe_to_peers,
) -> Optional[CandidateCost]:
    shard_size = get_shard_chunk_count(shard)

    if shard_size == 0 or shard.stripe is None:
        return None

    if state.incoming_bandwidths.get(repair_peer, 0.0) <= 0:
        return None

    repair_peer_elements = state.peer_elements.get(repair_peer, set())

    local_chunk_count = 0
    direct_chunk_count = 0
    missing_chunk_count = 0
    other_element_sources = []

    for el in shard.elements:
        if str(el).startswith("__PAD_"):
            continue

        if el in repair_peer_elements:
            local_chunk_count += 1
            continue

        src = _best_direct_source_for_element(
            state=state,
            element=el,
            repair_peer=repair_peer,
            failed_peer=failed_peer,
        )

        if src is not None:
            direct_chunk_count += 1
            other_element_sources.append(src)
        else:
            missing_chunk_count += 1

    stripe_peers = stripe_to_peers.get(shard.stripe, set())
    repair_peer_local_helper = repair_peer in stripe_peers

    needed_remote_helpers = n - 1 if repair_peer_local_helper else n
    needed_remote_helpers = max(0, needed_remote_helpers)

    remote_helpers = stripe_peers - {failed_peer, repair_peer}

    selected_helpers = []

    if missing_chunk_count > 0:
        selected_helpers = _select_greedy_helpers_for_scheduling(
            state=state,
            repair_peer=repair_peer,
            remote_helpers=remote_helpers,
            needed_remote_helpers=needed_remote_helpers,
        )

        if selected_helpers is None:
            return None

    incoming_chunk_count = (
        direct_chunk_count
        + missing_chunk_count * len(selected_helpers)
    )

    return CandidateCost(
        local_chunk_count=local_chunk_count,
        direct_chunk_count=direct_chunk_count,
        missing_chunk_count=missing_chunk_count,
        incoming_chunk_count=incoming_chunk_count,
        other_element_sources=other_element_sources,
        selected_helpers=selected_helpers,
    )


def _empty_repair_result(failed_peer: str) -> RepairResult:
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



class DynamicGlobalMaxMinRepairStrategy(RepairStrategy):
    def _incoming_time(self, state: SystemState, peer: str, chunks: int) -> float:
        if chunks <= 0:
            return 0.0

        incoming_bw = state.incoming_bandwidths.get(peer, 0.0)
        if incoming_bw <= 0:
            return float("inf")

        return (chunks * CHUNK_MB) / incoming_bw

    def run(self, state: SystemState, failed_peer: str, n: int, k: int) -> RepairResult:
        print("In FAST PRECOMPUTED Relocation-Aware Incoming-Only Global Max-Min Repair Strategy !!!")

        stripe_to_peers = build_stripe_to_peers(state.peers)
        peer_list = sorted(state.peers.keys())
        candidate_peers = [p for p in peer_list if p != failed_peer]

        failed_shards = [
            s for s in state.peers[failed_peer]
            if s.elements and s.stripe is not None
        ]

        if not failed_shards or not candidate_peers:
            return _empty_repair_result(failed_peer)

        failed_shards = sorted(failed_shards, key=lambda s: s.index)

        # ------------------------------------------------------------
        # PHASE 1: precompute same-stripe peers and shard sizes
        # ------------------------------------------------------------
        shard_precompute = {}

        for shard in failed_shards:
            shard_size = get_shard_chunk_count(shard)
            if shard_size == 0:
                continue

            shard_precompute[shard.index] = {
                "shard": shard,
                "shard_size": shard_size,
                "same_stripe_peers": set(stripe_to_peers.get(shard.stripe, set())),
            }

        unscheduled = [
            s for s in failed_shards
            if s.index in shard_precompute
        ]

        if not unscheduled:
            return _empty_repair_result(failed_peer)

        # ------------------------------------------------------------
        # PHASE 2: precompute candidate repair costs once
        # Equivalent to candidateCosts in your Go version
        # ------------------------------------------------------------
        candidate_costs = {}

        for shard in unscheduled:
            candidate_costs[shard.index] = {}

            for repair_peer in candidate_peers:
                cost = _build_candidate_cost_fast(
                    state=state,
                    failed_peer=failed_peer,
                    shard=shard,
                    repair_peer=repair_peer,
                    n=n,
                    stripe_to_peers=stripe_to_peers,
                )

                if cost is not None:
                    candidate_costs[shard.index][repair_peer] = cost

        peer_incoming_load = {
            p: 0
            for p in candidate_peers
        }

        scheduled_jobs: List[DynamicJob] = []

        # ------------------------------------------------------------
        # PHASE 3: scheduling loop
        # Uses only cached candidate costs
        # ------------------------------------------------------------
        while unscheduled:
            best_for_shard = {}

            for shard in unscheduled:
                pc = shard_precompute[shard.index]
                shard_size = pc["shard_size"]
                same_stripe_peers = pc["same_stripe_peers"]

                # Find best destination peer outside the same stripe
                best_dest_peer = None
                best_dest_time = float("inf")

                for final_peer in candidate_peers:
                    if final_peer in same_stripe_peers:
                        continue

                    dest_time = self._incoming_time(
                        state=state,
                        peer=final_peer,
                        chunks=peer_incoming_load[final_peer] + shard_size,
                    )

                    if (
                        dest_time < best_dest_time
                        or (
                            dest_time == best_dest_time
                            and (
                                best_dest_peer is None
                                or final_peer < best_dest_peer
                            )
                        )
                    ):
                        best_dest_peer = final_peer
                        best_dest_time = dest_time

                best_repair_peer = None
                best_final_peer = None
                best_cost = None
                best_completion = float("inf")
                best_relocated = False
                best_relocation_incoming = 0

                for repair_peer, cost in candidate_costs.get(shard.index, {}).items():
                    repair_time = self._incoming_time(
                        state=state,
                        peer=repair_peer,
                        chunks=peer_incoming_load[repair_peer] + cost.incoming_chunk_count,
                    )

                    if repair_time == float("inf"):
                        continue

                    repair_peer_has_same_stripe_shard = repair_peer in same_stripe_peers

                    if not repair_peer_has_same_stripe_shard:
                        final_peer = repair_peer
                        relocated = False
                        relocation_incoming = 0
                        completion = repair_time
                    else:
                        if best_dest_peer is None:
                            continue

                        final_peer = best_dest_peer
                        relocated = True
                        relocation_incoming = shard_size
                        completion = max(repair_time, best_dest_time)

                    if (
                        completion < best_completion
                        or (
                            completion == best_completion
                            and (
                                best_repair_peer is None
                                or repair_peer < best_repair_peer
                                or (
                                    repair_peer == best_repair_peer
                                    and final_peer < best_final_peer
                                )
                            )
                        )
                    ):
                        best_repair_peer = repair_peer
                        best_final_peer = final_peer
                        best_cost = cost
                        best_completion = completion
                        best_relocated = relocated
                        best_relocation_incoming = relocation_incoming

                if best_repair_peer is not None and best_final_peer is not None:
                    best_for_shard[shard.index] = {
                        "shard": shard,
                        "repair_peer": best_repair_peer,
                        "final_peer": best_final_peer,
                        "cost": best_cost,
                        "completion_time": best_completion,
                        "relocated": best_relocated,
                        "relocation_incoming_chunks": best_relocation_incoming,
                    }

            if not best_for_shard:
                break

            chosen_index = -1
            chosen_completion = -1.0
            chosen_shard = None

            for idx, shard in enumerate(unscheduled):
                cand = best_for_shard.get(shard.index)
                if cand is None:
                    continue

                if (
                    chosen_shard is None
                    or cand["completion_time"] > chosen_completion
                    or (
                        cand["completion_time"] == chosen_completion
                        and shard.index < chosen_shard.index
                    )
                ):
                    chosen_index = idx
                    chosen_completion = cand["completion_time"]
                    chosen_shard = shard

            if chosen_shard is None:
                break

            chosen = best_for_shard[chosen_shard.index]
            cost = chosen["cost"]

            repair_peer = chosen["repair_peer"]
            final_peer = chosen["final_peer"]
            relocated = chosen["relocated"]

            peer_incoming_load[repair_peer] += cost.incoming_chunk_count

            if relocated:
                peer_incoming_load[final_peer] += chosen["relocation_incoming_chunks"]

            job = DynamicJob(
                job_id=f"{failed_peer}:{chosen_shard.index}",
                repair_peer=repair_peer,
                steps=[],
                metadata={
                    "shard": chosen_shard,
                    "repair_peer": repair_peer,
                    "final_peer": final_peer,
                    "relocated": relocated,
                    "shard_size": shard_precompute[chosen_shard.index]["shard_size"],
                    "local_chunk_count": cost.local_chunk_count,
                    "direct_chunk_count": cost.direct_chunk_count,
                    "missing_chunk_count": cost.missing_chunk_count,
                    "other_element_sources": cost.other_element_sources,
                    "repair_incoming_chunks": cost.incoming_chunk_count,
                    "relocation_incoming_chunks": chosen["relocation_incoming_chunks"],
                    "estimated_completion_time": chosen["completion_time"],
                },
            )

            scheduled_jobs.append(job)

            print(
                "FAST PRECOMPUTED MAX-MIN assigned "
                f"shard={chosen_shard.index} "
                f"repairPeer={repair_peer} "
                f"finalPeer={final_peer} "
                f"relocated={relocated} "
                f"completion={chosen['completion_time']} "
                f"local={cost.local_chunk_count} "
                f"direct={cost.direct_chunk_count} "
                f"missing={cost.missing_chunk_count} "
                f"repairIncoming={cost.incoming_chunk_count} "
                f"relocationIncoming={chosen['relocation_incoming_chunks']}"
            )

            unscheduled.pop(chosen_index)

        return _evaluate_dynamic_assignments(
            assigned_jobs=scheduled_jobs,
            state=state,
            failed_peer=failed_peer,
            stripe_to_peers=stripe_to_peers,
            peer_list=peer_list,
            n=n,
        )


def _choose_overlap_then_alphabet_peer(
    candidate_peers,
    shard,
    state: SystemState,
    failed_peer: str,
):
    overlap_count = defaultdict(int)

    for el in shard.elements:
        for p in state.element_to_peers.get(el, set()):
            if p != failed_peer:
                overlap_count[p] += 1

    if overlap_count:
        max_overlap = max(overlap_count.values())
        tied_peers = [
            p for p, v in overlap_count.items()
            if v == max_overlap
        ]

        best_peer = sorted(tied_peers)[0]
        local_chunk_count = overlap_count[best_peer]
        return best_peer, local_chunk_count

    best_peer = sorted(candidate_peers)[0]
    return best_peer, 0


class SimWithoutLoadStrategy(RepairStrategy):
    def run(self, state: SystemState, failed_peer: str, n: int, k: int) -> RepairResult:
        print("In Sim without load !!!")

        stripe_to_peers = build_stripe_to_peers(state.peers)
        peer_list = sorted(state.peers.keys())

        peer_storage_chunks = _build_peer_storage_chunks(
            state=state,
            failed_peer=failed_peer,
        )

        current_stripe_to_peers = _copy_current_stripe_to_peers_without_failed(
            stripe_to_peers=stripe_to_peers,
            failed_peer=failed_peer,
        )

        target_traffic = defaultdict(float)
        total_storage_saved = 0.0
        total_traffic_in = 0.0
        total_traffic_out = 0.0

        contribution_count = defaultdict(int)
        contributor_traffic = defaultdict(float)

        shard_jobs: List[ShardRepairJob] = []
        repaired_assignments = []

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

            best_peer, _ = _choose_overlap_then_alphabet_peer(
                candidate_peers=candidate_peers,
                shard=shard,
                state=state,
                failed_peer=failed_peer,
            )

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

            eligible_helpers = stripe_to_peers[shard.stripe] - {failed_peer}
            if len(eligible_helpers) < n:
                continue

            available_helpers = list(eligible_helpers)

            same_stripe_peers = current_stripe_to_peers.get(shard.stripe, set())

            if best_peer in same_stripe_peers:
                final_peer = _choose_most_free_space_peer_without_same_stripe(
                    peer_storage_chunks=peer_storage_chunks,
                    current_stripe_to_peers=current_stripe_to_peers,
                    shard=shard,
                    failed_peer=failed_peer,
                )

                if final_peer is None:
                    continue

                output_target_peer = final_peer
                relocated = True
                traffic_out = shard_size * CHUNK_MB
            else:
                final_peer = best_peer
                output_target_peer = None
                relocated = False
                traffic_out = 0.0

            repaired_assignments.append((shard, final_peer))

            _register_repaired_shard_placement(
                peer_storage_chunks=peer_storage_chunks,
                current_stripe_to_peers=current_stripe_to_peers,
                shard=shard,
                final_peer=final_peer,
            )

            helper_senders_count = n - 1 if best_peer in eligible_helpers else n
            helper_senders_count = max(0, helper_senders_count)

            traffic_in = (
                direct_chunk_count * CHUNK_MB
                + missing_chunk_count * helper_senders_count * CHUNK_MB
            )

            target_traffic[best_peer] += traffic_in
            total_traffic_in += traffic_in

            if traffic_out > 0:
                target_traffic[final_peer] += traffic_out
                total_traffic_out += traffic_out
            else:
                total_storage_saved += (
                    local_chunk_count + direct_chunk_count
                ) * CHUNK_MB

            plans = build_chunk_repair_plans(
                repair_peer=best_peer,
                available_helpers=available_helpers,
                n=n,
                state=state,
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
                        "repair_peer": best_peer,
                        "final_peer": final_peer,
                        "relocated": relocated,
                    },
                )
            )

        completion_times, completed_transfers = simulate_parallel_shard_jobs(
            jobs=shard_jobs,
            bandwidth_matrix=state.bandwidth_matrix,
            incoming_bandwidths=state.incoming_bandwidths,
            outgoing_bandwidths=state.outgoing_bandwidths,
        )
        shard_download_times, shard_send_times = _phase_times_per_shard(
            jobs=shard_jobs,
            completed_transfers=completed_transfers,
        )
        (
            target_traffic,
            total_traffic_in,
            total_traffic_out,
            contributor_traffic,
            total_network_traffic,
        ) = _traffic_metrics_from_completed_transfers(completed_transfers)

        for tr in completed_transfers:
            contribution_count[tr.src] += 1

        total_repair_time = max(completion_times.values()) if completion_times else 0.0

        storage_before = _evaluate_storage_before_repair(state)

        storage_after = _evaluate_storage_after_repair(
            state=state,
            failed_peer=failed_peer,
            repaired_assignments=repaired_assignments,
        )

        storage_saved_after = storage_before - storage_after
        peer_storage_before_csv = _peer_storage_csv(
            _peer_storage_before_chunks(
                state=state,
                failed_peer=failed_peer,
            )
        )

        peer_storage_after_csv = _peer_storage_csv(
            _peer_storage_after_chunks(
                state=state,
                failed_peer=failed_peer,
                repaired_assignments=repaired_assignments,
            )
        )
        return _build_result(
            failed_peer=failed_peer,
            target_traffic=target_traffic,
            total_traffic_in=total_traffic_in,
            total_traffic_out=total_traffic_out,
            total_storage_saved=total_storage_saved,
            total_repair_time=total_repair_time,
            contribution_count=contribution_count,
            contributor_traffic=contributor_traffic,
            storage_before_repair=storage_before,
            storage_after_repair=storage_after,
            storage_saved_after_repair=storage_saved_after,
            shard_download_times=shard_download_times,
            shard_send_times=shard_send_times,
            total_network_traffic=total_network_traffic,
            peer_storage_before=peer_storage_before_csv,
            peer_storage_after=peer_storage_after_csv,
        )


class DynamicGlobalMaxMinMostFreeSpaceSendStrategy(RepairStrategy):
    """
    Same as DynamicGlobalMaxMinRepairStrategy for choosing repair peers.

    Difference:
    - If relocation is needed, final_peer is chosen as the most-free-space peer
      that does not already contain a shard from the same stripe.
    - Incoming bandwidth is used only for repair-peer scheduling, not for choosing
      the relocation destination.
    """

    def _incoming_time(self, state: SystemState, peer: str, chunks: int) -> float:
        if chunks <= 0:
            return 0.0

        incoming_bw = state.incoming_bandwidths.get(peer, 0.0)
        if incoming_bw <= 0:
            return float("inf")

        return (chunks * CHUNK_MB) / incoming_bw

    def run(self, state: SystemState, failed_peer: str, n: int, k: int) -> RepairResult:
        print("In FAST PRECOMPUTED Global Max-Min Repair Strategy with Most-Free-Space Send !!!")

        stripe_to_peers = build_stripe_to_peers(state.peers)
        peer_list = sorted(state.peers.keys())
        candidate_peers = [p for p in peer_list if p != failed_peer]

        failed_shards = [
            s for s in state.peers[failed_peer]
            if s.elements and s.stripe is not None
        ]

        if not failed_shards or not candidate_peers:
            return _empty_repair_result(failed_peer)

        failed_shards = sorted(failed_shards, key=lambda s: s.index)

        peer_storage_chunks = _build_peer_storage_chunks(
            state=state,
            failed_peer=failed_peer,
        )

        current_stripe_to_peers = _copy_current_stripe_to_peers_without_failed(
            stripe_to_peers=stripe_to_peers,
            failed_peer=failed_peer,
        )

        shard_precompute = {}

        for shard in failed_shards:
            shard_size = get_shard_chunk_count(shard)
            if shard_size == 0:
                continue

            shard_precompute[shard.index] = {
                "shard": shard,
                "shard_size": shard_size,
                "same_stripe_peers": set(
                    current_stripe_to_peers.get(shard.stripe, set())
                ),
            }

        unscheduled = [
            s for s in failed_shards
            if s.index in shard_precompute
        ]

        if not unscheduled:
            return _empty_repair_result(failed_peer)

        candidate_costs = {}

        for shard in unscheduled:
            candidate_costs[shard.index] = {}

            for repair_peer in candidate_peers:
                cost = _build_candidate_cost_fast(
                    state=state,
                    failed_peer=failed_peer,
                    shard=shard,
                    repair_peer=repair_peer,
                    n=n,
                    stripe_to_peers=stripe_to_peers,
                )

                if cost is not None:
                    candidate_costs[shard.index][repair_peer] = cost

        peer_incoming_load = {
            p: 0
            for p in candidate_peers
        }

        scheduled_jobs: List[DynamicJob] = []

        while unscheduled:
            best_for_shard = {}

            for shard in unscheduled:
                pc = shard_precompute[shard.index]
                shard_size = pc["shard_size"]
                same_stripe_peers = current_stripe_to_peers.get(shard.stripe, set())

                best_repair_peer = None
                best_final_peer = None
                best_cost = None
                best_completion = float("inf")
                best_relocated = False
                best_relocation_incoming = 0

                for repair_peer, cost in candidate_costs.get(shard.index, {}).items():
                    repair_time = self._incoming_time(
                        state=state,
                        peer=repair_peer,
                        chunks=peer_incoming_load[repair_peer] + cost.incoming_chunk_count,
                    )

                    if repair_time == float("inf"):
                        continue

                    repair_peer_has_same_stripe_shard = repair_peer in same_stripe_peers

                    if not repair_peer_has_same_stripe_shard:
                        final_peer = repair_peer
                        relocated = False
                        relocation_incoming = 0
                        completion = repair_time
                    else:
                        final_peer = _choose_most_free_space_peer_without_same_stripe(
                            peer_storage_chunks=peer_storage_chunks,
                            current_stripe_to_peers=current_stripe_to_peers,
                            shard=shard,
                            failed_peer=failed_peer,
                        )

                        if final_peer is None:
                            continue

                        relocated = True
                        relocation_incoming = shard_size

                        # IMPORTANT:
                        # Send destination does not affect scheduling completion here.
                        # Repair-peer selection still depends only on repair incoming time.
                        completion = repair_time

                    if (
                        completion < best_completion
                        or (
                            completion == best_completion
                            and (
                                best_repair_peer is None
                                or repair_peer < best_repair_peer
                                or (
                                    repair_peer == best_repair_peer
                                    and final_peer < best_final_peer
                                )
                            )
                        )
                    ):
                        best_repair_peer = repair_peer
                        best_final_peer = final_peer
                        best_cost = cost
                        best_completion = completion
                        best_relocated = relocated
                        best_relocation_incoming = relocation_incoming

                if best_repair_peer is not None and best_final_peer is not None:
                    best_for_shard[shard.index] = {
                        "shard": shard,
                        "repair_peer": best_repair_peer,
                        "final_peer": best_final_peer,
                        "cost": best_cost,
                        "completion_time": best_completion,
                        "relocated": best_relocated,
                        "relocation_incoming_chunks": best_relocation_incoming,
                    }

            if not best_for_shard:
                break

            chosen_index = -1
            chosen_completion = -1.0
            chosen_shard = None

            for idx, shard in enumerate(unscheduled):
                cand = best_for_shard.get(shard.index)
                if cand is None:
                    continue

                if (
                    chosen_shard is None
                    or cand["completion_time"] > chosen_completion
                    or (
                        cand["completion_time"] == chosen_completion
                        and shard.index < chosen_shard.index
                    )
                ):
                    chosen_index = idx
                    chosen_completion = cand["completion_time"]
                    chosen_shard = shard

            if chosen_shard is None:
                break

            chosen = best_for_shard[chosen_shard.index]
            cost = chosen["cost"]

            repair_peer = chosen["repair_peer"]
            final_peer = chosen["final_peer"]
            relocated = chosen["relocated"]

            peer_incoming_load[repair_peer] += cost.incoming_chunk_count

            if relocated:
                # Still track relocation load for accounting consistency,
                # but it was not used to choose final_peer.
                peer_incoming_load[final_peer] += chosen["relocation_incoming_chunks"]

            scheduled_jobs.append(
                DynamicJob(
                    job_id=f"{failed_peer}:{chosen_shard.index}",
                    repair_peer=repair_peer,
                    steps=[],
                    metadata={
                        "shard": chosen_shard,
                        "repair_peer": repair_peer,
                        "final_peer": final_peer,
                        "relocated": relocated,
                        "shard_size": shard_precompute[chosen_shard.index]["shard_size"],
                        "local_chunk_count": cost.local_chunk_count,
                        "direct_chunk_count": cost.direct_chunk_count,
                        "missing_chunk_count": cost.missing_chunk_count,
                        "other_element_sources": cost.other_element_sources,
                        "repair_incoming_chunks": cost.incoming_chunk_count,
                        "relocation_incoming_chunks": chosen["relocation_incoming_chunks"],
                        "estimated_completion_time": chosen["completion_time"],
                    },
                )
            )

            _register_repaired_shard_placement(
                peer_storage_chunks=peer_storage_chunks,
                current_stripe_to_peers=current_stripe_to_peers,
                shard=chosen_shard,
                final_peer=final_peer,
            )

            print(
                "FAST PRECOMPUTED MAX-MIN MFS-SEND assigned "
                f"shard={chosen_shard.index} "
                f"repairPeer={repair_peer} "
                f"finalPeer={final_peer} "
                f"relocated={relocated} "
                f"completion={chosen['completion_time']} "
                f"local={cost.local_chunk_count} "
                f"direct={cost.direct_chunk_count} "
                f"missing={cost.missing_chunk_count} "
                f"repairIncoming={cost.incoming_chunk_count} "
                f"relocationIncoming={chosen['relocation_incoming_chunks']}"
            )

            unscheduled.pop(chosen_index)

        return _evaluate_dynamic_assignments(
            assigned_jobs=scheduled_jobs,
            state=state,
            failed_peer=failed_peer,
            stripe_to_peers=stripe_to_peers,
            peer_list=peer_list,
            n=n,
        )


def _build_fixed_fastest_relocation_order(
    state: SystemState,
    failed_peer: str,
):
    """
    Build the fixed relocation preference once at the beginning.

    Highest incoming bandwidth first.
    Tie-break: lexicographic peer id.
    """
    return sorted(
        [p for p in state.peers if p != failed_peer],
        key=lambda p: (-state.incoming_bandwidths.get(p, 0.0), p),
    )


def _choose_fixed_fastest_valid_relocation_peer(
    fixed_relocation_order,
    current_stripe_to_peers,
    shard,
    failed_peer: str,
):
    """
    Pick the first peer from the fixed fastest order that does not already
    contain a shard from the same stripe.

    No storage/load update is used for choosing this peer.
    """
    same_stripe_peers = set(current_stripe_to_peers.get(shard.stripe, set()))
    forbidden = same_stripe_peers | {failed_peer}

    for peer in fixed_relocation_order:
        if peer not in forbidden:
            return peer

    return None


class BalancedFixedFastestSendStrategy(RepairStrategy):
    def run(self, state: SystemState, failed_peer: str, n: int, k: int) -> RepairResult:
        print("In Balanced with Fixed Fastest Send !!!")

        stripe_to_peers = build_stripe_to_peers(state.peers)
        peer_list = sorted(state.peers.keys())

        shards = [s for s in state.peers[failed_peer] if s.elements]
        if not shards:
            return _empty_repair_result(failed_peer)

        eligible_repair_peers = [p for p in peer_list if p != failed_peer]
        repair_load = {p: 0 for p in eligible_repair_peers}

        peer_storage_chunks = _build_peer_storage_chunks(state, failed_peer)
        current_stripe_to_peers = _copy_current_stripe_to_peers_without_failed(
            stripe_to_peers,
            failed_peer,
        )

        fixed_relocation_order = _build_fixed_fastest_relocation_order(
            state=state,
            failed_peer=failed_peer,
        )

        contribution_count = defaultdict(int)
        contributor_traffic = defaultdict(float)
        target_traffic = defaultdict(float)

        total_storage_saved = 0.0
        total_traffic_in = 0.0
        total_traffic_out = 0.0

        shard_jobs: List[ShardRepairJob] = []
        repaired_assignments = []

        for shard in shards:
            if shard.stripe is None:
                continue

            shard_chunk_count = get_shard_chunk_count(shard)
            if shard_chunk_count == 0:
                continue

            min_load = min(repair_load.values())
            candidate_peers = [
                p for p in eligible_repair_peers
                if repair_load[p] == min_load
            ]

            repair_peer = random.choice(candidate_peers)
            repair_load[repair_peer] += 1

            eligible_helpers = stripe_to_peers.get(shard.stripe, set()) - {failed_peer}
            if len(eligible_helpers) < n:
                continue

            available_helpers = list(eligible_helpers)

            local_chunk_count = len(
                shard.elements & state.peer_elements.get(repair_peer, set())
            )
            direct_chunk_count = 0
            missing_chunk_count = shard_chunk_count - local_chunk_count

            same_stripe_peers = current_stripe_to_peers.get(shard.stripe, set())

            if repair_peer in same_stripe_peers:
                final_peer = _choose_fixed_fastest_valid_relocation_peer(
                    fixed_relocation_order=fixed_relocation_order,
                    current_stripe_to_peers=current_stripe_to_peers,
                    shard=shard,
                    failed_peer=failed_peer,
                )

                if final_peer is None:
                    continue

                output_target_peer = final_peer
                relocated = True
                traffic_out = shard_chunk_count * CHUNK_MB
            else:
                final_peer = repair_peer
                output_target_peer = None
                relocated = False
                traffic_out = 0.0

            repaired_assignments.append((shard, final_peer))

            _register_repaired_shard_placement(
                peer_storage_chunks=peer_storage_chunks,
                current_stripe_to_peers=current_stripe_to_peers,
                shard=shard,
                final_peer=final_peer,
            )

            helper_senders_count = n - 1 if repair_peer in eligible_helpers else n
            helper_senders_count = max(0, helper_senders_count)

            traffic_in = missing_chunk_count * helper_senders_count * CHUNK_MB

            target_traffic[repair_peer] += traffic_in
            total_traffic_in += traffic_in

            if traffic_out > 0:
                target_traffic[final_peer] += traffic_out
                total_traffic_out += traffic_out
            else:
                total_storage_saved += local_chunk_count * CHUNK_MB

            plans = build_chunk_repair_plans(
                repair_peer=repair_peer,
                available_helpers=available_helpers,
                n=n,
                state=state,
                other_element_sources=[],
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
                        "final_peer": final_peer,
                        "relocated": relocated,
                    },
                )
            )

        completion_times, completed_transfers = simulate_parallel_shard_jobs(
            jobs=shard_jobs,
            bandwidth_matrix=state.bandwidth_matrix,
            incoming_bandwidths=state.incoming_bandwidths,
            outgoing_bandwidths=state.outgoing_bandwidths,
        )

        shard_download_times, shard_send_times = _phase_times_per_shard(
            jobs=shard_jobs,
            completed_transfers=completed_transfers,
        )

        (
            target_traffic,
            total_traffic_in,
            total_traffic_out,
            contributor_traffic,
            total_network_traffic,
        ) = _traffic_metrics_from_completed_transfers(completed_transfers)

        for tr in completed_transfers:
            if getattr(tr, "phase", "") == "download":
                contribution_count[tr.src] += 1

        total_repair_time = max(completion_times.values()) if completion_times else 0.0

        storage_before = _evaluate_storage_before_repair(state)
        storage_after = _evaluate_storage_after_repair(
            state=state,
            failed_peer=failed_peer,
            repaired_assignments=repaired_assignments,
        )
        storage_saved_after = storage_before - storage_after
        peer_storage_before_csv = _peer_storage_csv(
            _peer_storage_before_chunks(
                state=state,
                failed_peer=failed_peer,
            )
        )

        peer_storage_after_csv = _peer_storage_csv(
            _peer_storage_after_chunks(
                state=state,
                failed_peer=failed_peer,
                repaired_assignments=repaired_assignments,
            )
        )
        return _build_result(
            failed_peer=failed_peer,
            target_traffic=target_traffic,
            total_traffic_in=total_traffic_in,
            total_traffic_out=total_traffic_out,
            total_storage_saved=total_storage_saved,
            total_repair_time=total_repair_time,
            contribution_count=contribution_count,
            contributor_traffic=contributor_traffic,
            total_network_traffic=total_network_traffic,
            storage_before_repair=storage_before,
            storage_after_repair=storage_after,
            storage_saved_after_repair=storage_saved_after,
            shard_download_times=shard_download_times,
            shard_send_times=shard_send_times,
            peer_storage_before=peer_storage_before_csv,
            peer_storage_after=peer_storage_after_csv,
        )


class SimAwareFixedFastestSendStrategy(RepairStrategy):
    def run(self, state: SystemState, failed_peer: str, n: int, k: int) -> RepairResult:
        print("In SIM-Aware with Fixed Fastest Send !!!")

        stripe_to_peers = build_stripe_to_peers(state.peers)
        peer_list = sorted(state.peers.keys())

        peer_storage_chunks = _build_peer_storage_chunks(state, failed_peer)
        current_stripe_to_peers = _copy_current_stripe_to_peers_without_failed(
            stripe_to_peers,
            failed_peer,
        )

        fixed_relocation_order = _build_fixed_fastest_relocation_order(
            state=state,
            failed_peer=failed_peer,
        )

        target_traffic = defaultdict(float)
        total_storage_saved = 0.0
        total_traffic_in = 0.0
        total_traffic_out = 0.0

        contribution_count = defaultdict(int)
        contributor_traffic = defaultdict(float)

        shard_jobs: List[ShardRepairJob] = []
        repaired_assignments = []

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

            best_peer, _ = _choose_overlap_then_load_peer(
                candidate_peers=candidate_peers,
                shard=shard,
                state=state,
                failed_peer=failed_peer,
                peer_load=peer_load,
            )

            peer_load[best_peer] += 1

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
                shard_size - local_chunk_count - direct_chunk_count,
            )

            eligible_helpers = stripe_to_peers[shard.stripe] - {failed_peer}
            if len(eligible_helpers) < n:
                continue

            available_helpers = list(eligible_helpers)
            same_stripe_peers = current_stripe_to_peers.get(shard.stripe, set())

            if best_peer in same_stripe_peers:
                final_peer = _choose_fixed_fastest_valid_relocation_peer(
                    fixed_relocation_order=fixed_relocation_order,
                    current_stripe_to_peers=current_stripe_to_peers,
                    shard=shard,
                    failed_peer=failed_peer,
                )

                if final_peer is None:
                    continue

                output_target_peer = final_peer
                relocated = True
                traffic_out = shard_size * CHUNK_MB
            else:
                final_peer = best_peer
                output_target_peer = None
                relocated = False
                traffic_out = 0.0

            repaired_assignments.append((shard, final_peer))

            _register_repaired_shard_placement(
                peer_storage_chunks=peer_storage_chunks,
                current_stripe_to_peers=current_stripe_to_peers,
                shard=shard,
                final_peer=final_peer,
            )

            helper_senders_count = n - 1 if best_peer in eligible_helpers else n
            helper_senders_count = max(0, helper_senders_count)

            traffic_in = (
                direct_chunk_count * CHUNK_MB
                + missing_chunk_count * helper_senders_count * CHUNK_MB
            )

            target_traffic[best_peer] += traffic_in
            total_traffic_in += traffic_in

            if traffic_out > 0:
                target_traffic[final_peer] += traffic_out
                total_traffic_out += traffic_out
            else:
                total_storage_saved += (
                    local_chunk_count + direct_chunk_count
                ) * CHUNK_MB

            plans = build_chunk_repair_plans(
                repair_peer=best_peer,
                available_helpers=available_helpers,
                n=n,
                state=state,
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
                        "repair_peer": best_peer,
                        "final_peer": final_peer,
                        "relocated": relocated,
                    },
                )
            )

        completion_times, completed_transfers = simulate_parallel_shard_jobs(
            jobs=shard_jobs,
            bandwidth_matrix=state.bandwidth_matrix,
            incoming_bandwidths=state.incoming_bandwidths,
            outgoing_bandwidths=state.outgoing_bandwidths,
        )

        shard_download_times, shard_send_times = _phase_times_per_shard(
            jobs=shard_jobs,
            completed_transfers=completed_transfers,
        )

        (
            target_traffic,
            total_traffic_in,
            total_traffic_out,
            contributor_traffic,
            total_network_traffic,
        ) = _traffic_metrics_from_completed_transfers(completed_transfers)

        for tr in completed_transfers:
            if getattr(tr, "phase", "") == "download":
                contribution_count[tr.src] += 1

        total_repair_time = max(completion_times.values()) if completion_times else 0.0

        storage_before = _evaluate_storage_before_repair(state)
        storage_after = _evaluate_storage_after_repair(
            state=state,
            failed_peer=failed_peer,
            repaired_assignments=repaired_assignments,
        )
        storage_saved_after = storage_before - storage_after
        peer_storage_before_csv = _peer_storage_csv(
            _peer_storage_before_chunks(
                state=state,
                failed_peer=failed_peer,
            )
        )

        peer_storage_after_csv = _peer_storage_csv(
            _peer_storage_after_chunks(
                state=state,
                failed_peer=failed_peer,
                repaired_assignments=repaired_assignments,
            )
        )
        return _build_result(
            failed_peer=failed_peer,
            target_traffic=target_traffic,
            total_traffic_in=total_traffic_in,
            total_traffic_out=total_traffic_out,
            total_storage_saved=total_storage_saved,
            total_repair_time=total_repair_time,
            contribution_count=contribution_count,
            contributor_traffic=contributor_traffic,
            total_network_traffic=total_network_traffic,
            storage_before_repair=storage_before,
            storage_after_repair=storage_after,
            storage_saved_after_repair=storage_saved_after,
            shard_download_times=shard_download_times,
            shard_send_times=shard_send_times,
            peer_storage_before=peer_storage_before_csv,
            peer_storage_after=peer_storage_after_csv,
        )


class SimWithoutLoadFixedFastestSendStrategy(RepairStrategy):
    def run(self, state: SystemState, failed_peer: str, n: int, k: int) -> RepairResult:
        print("In SIM Without Load with Fixed Fastest Send !!!")

        stripe_to_peers = build_stripe_to_peers(state.peers)

        peer_storage_chunks = _build_peer_storage_chunks(state, failed_peer)
        current_stripe_to_peers = _copy_current_stripe_to_peers_without_failed(
            stripe_to_peers,
            failed_peer,
        )

        fixed_relocation_order = _build_fixed_fastest_relocation_order(
            state=state,
            failed_peer=failed_peer,
        )

        target_traffic = defaultdict(float)
        total_storage_saved = 0.0
        total_traffic_in = 0.0
        total_traffic_out = 0.0

        contribution_count = defaultdict(int)
        contributor_traffic = defaultdict(float)

        shard_jobs: List[ShardRepairJob] = []
        repaired_assignments = []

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

            best_peer, _ = _choose_overlap_then_alphabet_peer(
                candidate_peers=candidate_peers,
                shard=shard,
                state=state,
                failed_peer=failed_peer,
            )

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
                shard_size - local_chunk_count - direct_chunk_count,
            )

            eligible_helpers = stripe_to_peers[shard.stripe] - {failed_peer}
            if len(eligible_helpers) < n:
                continue

            available_helpers = list(eligible_helpers)
            same_stripe_peers = current_stripe_to_peers.get(shard.stripe, set())

            if best_peer in same_stripe_peers:
                final_peer = _choose_fixed_fastest_valid_relocation_peer(
                    fixed_relocation_order=fixed_relocation_order,
                    current_stripe_to_peers=current_stripe_to_peers,
                    shard=shard,
                    failed_peer=failed_peer,
                )

                if final_peer is None:
                    continue

                output_target_peer = final_peer
                relocated = True
                traffic_out = shard_size * CHUNK_MB
            else:
                final_peer = best_peer
                output_target_peer = None
                relocated = False
                traffic_out = 0.0

            repaired_assignments.append((shard, final_peer))

            _register_repaired_shard_placement(
                peer_storage_chunks=peer_storage_chunks,
                current_stripe_to_peers=current_stripe_to_peers,
                shard=shard,
                final_peer=final_peer,
            )

            helper_senders_count = n - 1 if best_peer in eligible_helpers else n
            helper_senders_count = max(0, helper_senders_count)

            traffic_in = (
                direct_chunk_count * CHUNK_MB
                + missing_chunk_count * helper_senders_count * CHUNK_MB
            )

            target_traffic[best_peer] += traffic_in
            total_traffic_in += traffic_in

            if traffic_out > 0:
                target_traffic[final_peer] += traffic_out
                total_traffic_out += traffic_out
            else:
                total_storage_saved += (
                    local_chunk_count + direct_chunk_count
                ) * CHUNK_MB

            plans = build_chunk_repair_plans(
                repair_peer=best_peer,
                available_helpers=available_helpers,
                n=n,
                state=state,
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
                        "repair_peer": best_peer,
                        "final_peer": final_peer,
                        "relocated": relocated,
                    },
                )
            )

        completion_times, completed_transfers = simulate_parallel_shard_jobs(
            jobs=shard_jobs,
            bandwidth_matrix=state.bandwidth_matrix,
            incoming_bandwidths=state.incoming_bandwidths,
            outgoing_bandwidths=state.outgoing_bandwidths,
        )

        shard_download_times, shard_send_times = _phase_times_per_shard(
            jobs=shard_jobs,
            completed_transfers=completed_transfers,
        )

        (
            target_traffic,
            total_traffic_in,
            total_traffic_out,
            contributor_traffic,
            total_network_traffic,
        ) = _traffic_metrics_from_completed_transfers(completed_transfers)

        for tr in completed_transfers:
            if getattr(tr, "phase", "") == "download":
                contribution_count[tr.src] += 1

        total_repair_time = max(completion_times.values()) if completion_times else 0.0

        storage_before = _evaluate_storage_before_repair(state)
        storage_after = _evaluate_storage_after_repair(
            state=state,
            failed_peer=failed_peer,
            repaired_assignments=repaired_assignments,
        )
        storage_saved_after = storage_before - storage_after
        peer_storage_before_csv = _peer_storage_csv(
            _peer_storage_before_chunks(
                state=state,
                failed_peer=failed_peer,
            )
        )

        peer_storage_after_csv = _peer_storage_csv(
            _peer_storage_after_chunks(
                state=state,
                failed_peer=failed_peer,
                repaired_assignments=repaired_assignments,
            )
        )
        return _build_result(
            failed_peer=failed_peer,
            target_traffic=target_traffic,
            total_traffic_in=total_traffic_in,
            total_traffic_out=total_traffic_out,
            total_storage_saved=total_storage_saved,
            total_repair_time=total_repair_time,
            contribution_count=contribution_count,
            contributor_traffic=contributor_traffic,
            total_network_traffic=total_network_traffic,
            storage_before_repair=storage_before,
            storage_after_repair=storage_after,
            storage_saved_after_repair=storage_saved_after,
            shard_download_times=shard_download_times,
            shard_send_times=shard_send_times,
            peer_storage_before=peer_storage_before_csv,
            peer_storage_after=peer_storage_after_csv,
        )



class DynamicGlobalMaxMinFixedFastestSendStrategy(RepairStrategy):
    def _incoming_time(self, state: SystemState, peer: str, chunks: int) -> float:
        if chunks <= 0:
            return 0.0

        incoming_bw = state.incoming_bandwidths.get(peer, 0.0)
        if incoming_bw <= 0:
            return float("inf")

        return (chunks * CHUNK_MB) / incoming_bw

    def run(self, state: SystemState, failed_peer: str, n: int, k: int) -> RepairResult:
        print("In Max-Min with Fixed Fastest Send !!!")

        stripe_to_peers = build_stripe_to_peers(state.peers)
        peer_list = sorted(state.peers.keys())
        candidate_peers = [p for p in peer_list if p != failed_peer]

        failed_shards = [
            s for s in state.peers[failed_peer]
            if s.elements and s.stripe is not None
        ]

        if not failed_shards or not candidate_peers:
            return _empty_repair_result(failed_peer)

        failed_shards = sorted(failed_shards, key=lambda s: s.index)

        current_stripe_to_peers = _copy_current_stripe_to_peers_without_failed(
            stripe_to_peers,
            failed_peer,
        )

        fixed_relocation_order = _build_fixed_fastest_relocation_order(
            state=state,
            failed_peer=failed_peer,
        )

        shard_precompute = {}

        for shard in failed_shards:
            shard_size = get_shard_chunk_count(shard)
            if shard_size == 0:
                continue

            shard_precompute[shard.index] = {
                "shard": shard,
                "shard_size": shard_size,
            }

        unscheduled = [
            s for s in failed_shards
            if s.index in shard_precompute
        ]

        if not unscheduled:
            return _empty_repair_result(failed_peer)

        candidate_costs = {}

        for shard in unscheduled:
            candidate_costs[shard.index] = {}

            for repair_peer in candidate_peers:
                cost = _build_candidate_cost_fast(
                    state=state,
                    failed_peer=failed_peer,
                    shard=shard,
                    repair_peer=repair_peer,
                    n=n,
                    stripe_to_peers=stripe_to_peers,
                )

                if cost is not None:
                    candidate_costs[shard.index][repair_peer] = cost

        peer_incoming_load = {p: 0 for p in candidate_peers}
        scheduled_jobs: List[DynamicJob] = []

        while unscheduled:
            best_for_shard = {}

            for shard in unscheduled:
                shard_size = shard_precompute[shard.index]["shard_size"]
                same_stripe_peers = current_stripe_to_peers.get(shard.stripe, set())

                best_repair_peer = None
                best_final_peer = None
                best_cost = None
                best_completion = float("inf")
                best_relocated = False
                best_relocation_incoming = 0

                for repair_peer, cost in candidate_costs.get(shard.index, {}).items():
                    repair_time = self._incoming_time(
                        state=state,
                        peer=repair_peer,
                        chunks=peer_incoming_load[repair_peer] + cost.incoming_chunk_count,
                    )

                    if repair_time == float("inf"):
                        continue

                    if repair_peer not in same_stripe_peers:
                        final_peer = repair_peer
                        relocated = False
                        relocation_incoming = 0
                        completion = repair_time
                    else:
                        final_peer = _choose_fixed_fastest_valid_relocation_peer(
                            fixed_relocation_order=fixed_relocation_order,
                            current_stripe_to_peers=current_stripe_to_peers,
                            shard=shard,
                            failed_peer=failed_peer,
                        )

                        if final_peer is None:
                            continue

                        relocated = True
                        relocation_incoming = shard_size

                        # Repair peer is still selected only by repair incoming cost.
                        completion = repair_time

                    if (
                        completion < best_completion
                        or (
                            completion == best_completion
                            and (
                                best_repair_peer is None
                                or repair_peer < best_repair_peer
                                or (
                                    repair_peer == best_repair_peer
                                    and final_peer < best_final_peer
                                )
                            )
                        )
                    ):
                        best_repair_peer = repair_peer
                        best_final_peer = final_peer
                        best_cost = cost
                        best_completion = completion
                        best_relocated = relocated
                        best_relocation_incoming = relocation_incoming

                if best_repair_peer is not None and best_final_peer is not None:
                    best_for_shard[shard.index] = {
                        "shard": shard,
                        "repair_peer": best_repair_peer,
                        "final_peer": best_final_peer,
                        "cost": best_cost,
                        "completion_time": best_completion,
                        "relocated": best_relocated,
                        "relocation_incoming_chunks": best_relocation_incoming,
                    }

            if not best_for_shard:
                break

            chosen_index = -1
            chosen_completion = -1.0
            chosen_shard = None

            for idx, shard in enumerate(unscheduled):
                cand = best_for_shard.get(shard.index)
                if cand is None:
                    continue

                if (
                    chosen_shard is None
                    or cand["completion_time"] > chosen_completion
                    or (
                        cand["completion_time"] == chosen_completion
                        and shard.index < chosen_shard.index
                    )
                ):
                    chosen_index = idx
                    chosen_completion = cand["completion_time"]
                    chosen_shard = shard

            if chosen_shard is None:
                break

            chosen = best_for_shard[chosen_shard.index]
            cost = chosen["cost"]

            repair_peer = chosen["repair_peer"]
            final_peer = chosen["final_peer"]
            relocated = chosen["relocated"]

            peer_incoming_load[repair_peer] += cost.incoming_chunk_count

            if relocated:
                peer_incoming_load[final_peer] += chosen["relocation_incoming_chunks"]

            scheduled_jobs.append(
                DynamicJob(
                    job_id=f"{failed_peer}:{chosen_shard.index}",
                    repair_peer=repair_peer,
                    steps=[],
                    metadata={
                        "shard": chosen_shard,
                        "repair_peer": repair_peer,
                        "final_peer": final_peer,
                        "relocated": relocated,
                        "shard_size": shard_precompute[chosen_shard.index]["shard_size"],
                        "local_chunk_count": cost.local_chunk_count,
                        "direct_chunk_count": cost.direct_chunk_count,
                        "missing_chunk_count": cost.missing_chunk_count,
                        "other_element_sources": cost.other_element_sources,
                        "repair_incoming_chunks": cost.incoming_chunk_count,
                        "relocation_incoming_chunks": chosen["relocation_incoming_chunks"],
                        "estimated_completion_time": chosen["completion_time"],
                    },
                )
            )

            _register_repaired_shard_placement(
                peer_storage_chunks={p: 0 for p in candidate_peers},
                current_stripe_to_peers=current_stripe_to_peers,
                shard=chosen_shard,
                final_peer=final_peer,
            )

            unscheduled.pop(chosen_index)

        return _evaluate_dynamic_assignments(
            assigned_jobs=scheduled_jobs,
            state=state,
            failed_peer=failed_peer,
            stripe_to_peers=stripe_to_peers,
            peer_list=peer_list,
            n=n,
        )



