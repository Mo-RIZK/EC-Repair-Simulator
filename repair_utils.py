from dataclasses import dataclass, field
from collections import defaultdict
from typing import Dict, List, Set, Tuple, Optional


CHUNK_MB = 0.25
EPS = 1e-12


@dataclass(frozen=True)
class TransferFlow:
    src: str
    dst: str
    size_mb: float


@dataclass(frozen=True)
class ActiveTransfer:
    """
    Final completed transfer record returned by the simulator.
    """
    src: str
    dst: str
    start_time: float
    end_time: float
    size_mb: float

    job_id: str = ""
    phase: str = ""      # "download" or "send"


@dataclass(frozen=True)
class ChunkRepairPlan:
    repair_flows: Tuple[TransferFlow, ...]
    send_flow: Optional[TransferFlow]
    kind: str


@dataclass
class ShardRepairJob:
    job_id: str
    plans: List[ChunkRepairPlan]
    metadata: dict = field(default_factory=dict)


@dataclass
class RunningTransfer:
    """
    Mutable in-flight transfer used internally by the fluid simulator.
    """
    flow_id: str
    src: str
    dst: str
    size_mb: float
    remaining_mb: float
    start_time: float

    job_id: str
    phase: str      # "download" or "send"

    current_rate: float = 0.0


def get_shard_chunk_count(shard) -> int:
    return len(shard.elements) if shard.elements else 0


def build_stripe_to_peers(peers) -> Dict[int, Set[str]]:
    stripe_to_peers = defaultdict(set)
    for p_shards in peers.values():
        for shard in p_shards:
            if shard.stripe is not None:
                stripe_to_peers[shard.stripe].add(shard.peer)
    return stripe_to_peers


def _select_most_free_space_peer(peers, excluded_peers=None):
    excluded_peers = excluded_peers or set()

    candidates = []
    for peer_id, peer_shards in peers.items():
        if peer_id in excluded_peers:
            continue

        used_chunks = sum(get_shard_chunk_count(shard) for shard in peer_shards)
        candidates.append((used_chunks, peer_id))

    if not candidates:
        return None

    # Least used chunks = most free space
    return min(candidates, key=lambda x: (x[0], x[1]))[1]
def _helper_effective_score_inside_plan(
    helper: str,
    repair_peer: str,
    state,
) -> float:
    if helper == repair_peer:
        return float("inf")

    link_bw = state.bandwidth_matrix.get((helper, repair_peer), 0.0)
    helper_out = state.outgoing_bandwidths.get(helper, 0.0)
    repair_in = state.incoming_bandwidths.get(repair_peer, 0.0)

    return min(link_bw, helper_out, repair_in)


def _select_best_helpers_inside_plan(
    available_helpers: List[str],
    repair_peer: str,
    n: int,
    state,
) -> List[str]:
    if state is None:
        return sorted(available_helpers)[:n]

    return sorted(
        available_helpers,
        key=lambda h: (-_helper_effective_score_inside_plan(h, repair_peer, state), h)
    )[:n]


def build_chunk_repair_plans(
    repair_peer: str,
    available_helpers: List[str],
    n: int,
    state,
    other_element_sources: List[str],
    local_chunk_count: int,
    missing_chunk_count: int,
    peers=None,
    output_target_peer: Optional[str] = None,
    excluded_destination_peers=None,
) -> List[ChunkRepairPlan]:
    """
    Chunk-level plans with pipelined send.

    The caller provides available helpers only.
    This function selects the best n helpers internally.
    """
    plans: List[ChunkRepairPlan] = []

    selected_helpers = _select_best_helpers_inside_plan(
        available_helpers=available_helpers,
        repair_peer=repair_peer,
        n=n,
        state=state,
    )

    helper_senders = [h for h in selected_helpers if h != repair_peer]

    if output_target_peer == "MFF":
        if peers is None:
            output_target_peer = None
        else:
            output_target_peer = _select_most_free_space_peer(
                peers=peers,
                excluded_peers=excluded_destination_peers or set(),
            )

    # Local chunks
    for _ in range(max(0, local_chunk_count)):
        send_flow = None

        if output_target_peer is not None and output_target_peer != repair_peer:
            send_flow = TransferFlow(
                src=repair_peer,
                dst=output_target_peer,
                size_mb=CHUNK_MB,
            )

        plans.append(
            ChunkRepairPlan(
                repair_flows=tuple(),
                send_flow=send_flow,
                kind="local_chunk",
            )
        )

    # Direct-source chunks
    for src_peer in other_element_sources:
        if src_peer == repair_peer:
            continue

        send_flow = None

        if output_target_peer is not None and output_target_peer != repair_peer:
            send_flow = TransferFlow(
                src=repair_peer,
                dst=output_target_peer,
                size_mb=CHUNK_MB,
            )

        plans.append(
            ChunkRepairPlan(
                repair_flows=(
                    TransferFlow(
                        src=src_peer,
                        dst=repair_peer,
                        size_mb=CHUNK_MB,
                    ),
                ),
                send_flow=send_flow,
                kind="direct_fetch",
            )
        )

    # Missing chunks: helpers contribute concurrently
    for _ in range(max(0, missing_chunk_count)):
        repair_flows = tuple(
            TransferFlow(
                src=helper,
                dst=repair_peer,
                size_mb=CHUNK_MB,
            )
            for helper in helper_senders
        )

        send_flow = None

        if output_target_peer is not None and output_target_peer != repair_peer:
            send_flow = TransferFlow(
                src=repair_peer,
                dst=output_target_peer,
                size_mb=CHUNK_MB,
            )

        plans.append(
            ChunkRepairPlan(
                repair_flows=repair_flows,
                send_flow=send_flow,
                kind="helper_reconstruct",
            )
        )

    return plans
def build_chunk_repair_plans_old(
    repair_peer: str,
    selected_helpers: List[str],
    other_element_sources: List[str],
    local_chunk_count: int,
    missing_chunk_count: int,
    peers=None,
    output_target_peer: Optional[str] = None,
    excluded_destination_peers=None,
) -> List[ChunkRepairPlan]:
    """
    Chunk-level plans with pipelined send.

    Semantics
    ---------
    - local chunks are immediately available on the repair peer
    - direct-source chunks are fetched one by one
    - missing chunks are reconstructed one by one using helpers
    - once a chunk becomes available, its send can start immediately
    - later chunk repairs can overlap with earlier chunk sends
    """
    plans: List[ChunkRepairPlan] = []


    helper_senders = [h for h in selected_helpers if h != repair_peer]

    # Local chunks: already available, so only send if needed.
    if output_target_peer == "MFF":
        if peers is None:
            output_target_peer = None
        else:
            output_target_peer = _select_most_free_space_peer(
                peers=peers,
                excluded_peers=excluded_destination_peers or set(),
            )
    for _ in range(max(0, local_chunk_count)):
        send_flow = None
        if output_target_peer is not None and output_target_peer != repair_peer:
            send_flow = TransferFlow(
                src=repair_peer,
                dst=output_target_peer,
                size_mb=CHUNK_MB,
            )

        plans.append(
            ChunkRepairPlan(
                repair_flows=tuple(),
                send_flow=send_flow,
                kind="local_chunk",
            )
        )

    # Direct-source chunks: one incoming chunk then optional send.
    for src_peer in other_element_sources:
        if src_peer == repair_peer:
            continue

        send_flow = None
        if output_target_peer is not None and output_target_peer != repair_peer:
            send_flow = TransferFlow(
                src=repair_peer,
                dst=output_target_peer,
                size_mb=CHUNK_MB,
            )

        plans.append(
            ChunkRepairPlan(
                repair_flows=(
                    TransferFlow(
                        src=src_peer,
                        dst=repair_peer,
                        size_mb=CHUNK_MB,
                    ),
                ),
                send_flow=send_flow,
                kind="direct_fetch",
            )
        )

    # Missing chunks: all helpers contribute concurrently for that chunk.
    for _ in range(max(0, missing_chunk_count)):
        repair_flows = tuple(
            TransferFlow(
                src=helper,
                dst=repair_peer,
                size_mb=CHUNK_MB,
            )
            for helper in helper_senders
        )

        send_flow = None
        if output_target_peer is not None and output_target_peer != repair_peer:
            send_flow = TransferFlow(
                src=repair_peer,
                dst=output_target_peer,
                size_mb=CHUNK_MB,
            )

        plans.append(
            ChunkRepairPlan(
                repair_flows=repair_flows,
                send_flow=send_flow,
                kind="helper_reconstruct",
            )
        )

    return plans


def _is_active(transfer: ActiveTransfer, t: float) -> bool:
    return transfer.start_time <= t < transfer.end_time


def _count_background_contention(
    background_transfers: List[ActiveTransfer],
    t: float,
) -> Tuple[Dict[str, int], Dict[str, int]]:
    """
    Count incoming/outgoing contention contributed by immutable background transfers.
    These are optional pre-existing transfers passed into the simulator.
    """
    in_count = defaultdict(int)
    out_count = defaultdict(int)

    for tr in background_transfers:
        if _is_active(tr, t):
            in_count[tr.dst] += 1
            out_count[tr.src] += 1

    return in_count, out_count


def _recompute_running_rates(
    running_transfers: Dict[str, RunningTransfer],
    current_time: float,
    bandwidth_matrix: Dict[Tuple[str, str], float],
    incoming_bandwidths: Dict[str, float],
    outgoing_bandwidths: Dict[str, float],
    background_transfers: List[ActiveTransfer],
) -> bool:
    """
    Recompute the instantaneous rate of every currently running transfer.

    Returns False if some active transfer becomes impossible to progress.
    """
    bg_in_count, bg_out_count = _count_background_contention(background_transfers, current_time)

    in_count = defaultdict(int, bg_in_count)
    out_count = defaultdict(int, bg_out_count)

    for rt in running_transfers.values():
        in_count[rt.dst] += 1
        out_count[rt.src] += 1

    for rt in running_transfers.values():
        if rt.remaining_mb <= EPS:
            rt.current_rate = 0.0
            continue

        total_in = in_count[rt.dst]
        total_out = out_count[rt.src]

        if total_in <= 0 or total_out <= 0:
            return False

        in_bw = incoming_bandwidths.get(rt.dst, 0.0)
        out_bw = outgoing_bandwidths.get(rt.src, 0.0)

        if in_bw <= 0 or out_bw <= 0:
            return False

        if rt.src == rt.dst:
            link_bw = float("inf")
        else:
            link_bw = bandwidth_matrix.get((rt.src, rt.dst), 0.0)

        if link_bw <= 0:
            return False

        rt.current_rate = min(
            link_bw,
            in_bw / total_in,
            out_bw / total_out,
        )

        if rt.current_rate <= 0:
            return False

    return True


def _advance_running_transfers(
    running_transfers: Dict[str, RunningTransfer],
    delta_t: float,
) -> None:
    """
    Advance all active transfers by delta_t using their current rates.
    """
    if delta_t <= 0:
        return

    for rt in running_transfers.values():
        if rt.remaining_mb > EPS and rt.current_rate > 0:
            rt.remaining_mb = max(0.0, rt.remaining_mb - rt.current_rate * delta_t)


def simulate_parallel_shard_jobs(
    jobs: List[ShardRepairJob],
    bandwidth_matrix: Dict[Tuple[str, str], float],
    incoming_bandwidths: Dict[str, float],
    outgoing_bandwidths: Dict[str, float],
    initial_active_transfers: Optional[List[ActiveTransfer]] = None,
) -> Tuple[Dict[str, float], List[ActiveTransfer]]:
    """

    Properties
    ----------
    - all shard repairs start at the same time
    - chunk repair inside each shard is sequential
    - send of a repaired chunk starts as soon as that chunk becomes available
    - send(chunk i) can overlap with repair(chunk i+1)
    - rates of already running transfers are recomputed whenever the active set changes
      (i.e. when a flow starts or finishes)

    Returns
    -------
    completion_times:
        job_id -> absolute completion time
    completed_transfers:
        list of completed transfer records with actual start/end times
    """
    background_transfers: List[ActiveTransfer] = list(initial_active_transfers) if initial_active_transfers else []
    completed_transfers: List[ActiveTransfer] = list(background_transfers)

    job_state = {
        job.job_id: {
            "cursor": 0,
            "repair_ready_time": 0.0,
            "completion_time": 0.0,
            "plans": job.plans,
        }
        for job in jobs
    }

    pending_send_events: List[Tuple[float, str, TransferFlow]] = []

    # All currently running flows
    running_transfers: Dict[str, RunningTransfer] = {}

    # For repair groups: a chunk becomes available only when all its repair flows complete
    repair_groups: Dict[str, Dict[str, object]] = {}
    flow_to_repair_group: Dict[str, str] = {}

    # For send flows: when send flow finishes, job completion time may advance
    send_flow_to_job: Dict[str, str] = {}

    flow_counter = 0
    repair_group_counter = 0
    current_time = 0.0

    def next_unfinished_jobs() -> List[str]:
        return [
            job_id for job_id, st in job_state.items()
            if st["cursor"] < len(st["plans"])
        ]

    def consume_zero_repair_plans_at_time(t: float) -> None:
        """
        Consume all shard plans whose repair_flows are empty and whose shard is ready at time t.
        This can chain multiple local chunks at the same instant.
        """
        progressed = True
        while progressed:
            progressed = False
            for job_id in list(next_unfinished_jobs()):
                st = job_state[job_id]

                if abs(st["repair_ready_time"] - t) > EPS:
                    continue
                if st["cursor"] >= len(st["plans"]):
                    continue

                plan = st["plans"][st["cursor"]]
                if plan.repair_flows:
                    continue

                # Chunk is immediately available at time t
                if plan.send_flow is not None:
                    pending_send_events.append((t, job_id, plan.send_flow))
                else:
                    st["completion_time"] = max(st["completion_time"], t)

                st["cursor"] += 1
                st["repair_ready_time"] = t
                progressed = True

    def start_send_events_at_time(t: float) -> None:
        nonlocal flow_counter

        remaining_events: List[Tuple[float, str, TransferFlow]] = []

        for start_time, job_id, flow in pending_send_events:
            if abs(start_time - t) <= EPS:
                flow_id = f"FLOW::SEND::{flow_counter}"
                flow_counter += 1

                running_transfers[flow_id] = RunningTransfer(
                    flow_id=flow_id,
                    src=flow.src,
                    dst=flow.dst,
                    size_mb=flow.size_mb,
                    remaining_mb=flow.size_mb,
                    start_time=t,

                    job_id=job_id,
                    phase="send",
                )
                send_flow_to_job[flow_id] = job_id
            else:
                remaining_events.append((start_time, job_id, flow))

        pending_send_events.clear()
        pending_send_events.extend(remaining_events)

    def start_repair_tasks_at_time(t: float) -> None:
        nonlocal flow_counter, repair_group_counter

        for job_id in next_unfinished_jobs():
            st = job_state[job_id]

            if abs(st["repair_ready_time"] - t) > EPS:
                continue
            if st["cursor"] >= len(st["plans"]):
                continue

            plan = st["plans"][st["cursor"]]

            # Zero-flow plans are handled elsewhere
            if not plan.repair_flows:
                continue

            group_id = f"RG::{repair_group_counter}"
            repair_group_counter += 1

            group_flow_ids: List[str] = []

            for flow in plan.repair_flows:
                flow_id = f"FLOW::REPAIR::{flow_counter}"
                flow_counter += 1

                running_transfers[flow_id] = RunningTransfer(
                    flow_id=flow_id,
                    src=flow.src,
                    dst=flow.dst,
                    size_mb=flow.size_mb,
                    remaining_mb=flow.size_mb,
                    start_time=t,

                    job_id=job_id,
                    phase="download",
                )
                flow_to_repair_group[flow_id] = group_id
                group_flow_ids.append(flow_id)

            repair_groups[group_id] = {
                "job_id": job_id,
                "flow_ids": set(group_flow_ids),
                "send_flow": plan.send_flow,
            }

    def complete_flows_at_time(t: float) -> None:
        """
        Process all running flows that have completed by time t.
        A repair chunk becomes available only when all repair flows of its group are done.
        """
        completed_now = [
            flow_id
            for flow_id, rt in running_transfers.items()
            if rt.remaining_mb <= EPS
        ]

        if not completed_now:
            return

        for flow_id in completed_now:
            rt = running_transfers.pop(flow_id)

            completed_transfers.append(
                ActiveTransfer(
                    src=rt.src,
                    dst=rt.dst,
                    start_time=rt.start_time,
                    end_time=t,
                    size_mb=rt.size_mb,

                    job_id=rt.job_id,
                    phase=rt.phase,
                )
            )

            # Send flow finished
            if flow_id in send_flow_to_job:
                job_id = send_flow_to_job.pop(flow_id)
                job_state[job_id]["completion_time"] = max(job_state[job_id]["completion_time"], t)
                continue

            # Repair flow finished
            if flow_id in flow_to_repair_group:
                group_id = flow_to_repair_group.pop(flow_id)
                group = repair_groups[group_id]
                group["flow_ids"].discard(flow_id)

                # If all flows for this repair chunk finished, chunk is now available
                if not group["flow_ids"]:
                    job_id = group["job_id"]
                    send_flow = group["send_flow"]

                    st = job_state[job_id]

                    # The current cursor plan has just finished
                    if send_flow is not None:
                        pending_send_events.append((t, job_id, send_flow))
                    else:
                        st["completion_time"] = max(st["completion_time"], t)

                    st["cursor"] += 1
                    st["repair_ready_time"] = t

                    del repair_groups[group_id]

    def compute_next_arrival_time(after_time: float) -> Optional[float]:
        candidates: List[float] = []

        for job_id in next_unfinished_jobs():
            t_ready = job_state[job_id]["repair_ready_time"]
            if t_ready > after_time + EPS:
                candidates.append(t_ready)

        for t_send, _, _ in pending_send_events:
            if t_send > after_time + EPS:
                candidates.append(t_send)

        if not candidates:
            return None
        return min(candidates)

    while True:
        # 1) First, process everything that happens exactly at current_time:
        #    - local/no-repair chunk plans
        #    - send events whose release time is now
        #    - repair tasks whose release time is now
        consume_zero_repair_plans_at_time(current_time)
        start_send_events_at_time(current_time)
        start_repair_tasks_at_time(current_time)

        # If new flows started, rates must be recomputed under the current active set
        if running_transfers:
            ok = _recompute_running_rates(
                running_transfers=running_transfers,
                current_time=current_time,
                bandwidth_matrix=bandwidth_matrix,
                incoming_bandwidths=incoming_bandwidths,
                outgoing_bandwidths=outgoing_bandwidths,
                background_transfers=background_transfers,
            )
            if not ok:
                completion_times = {job_id: float("inf") for job_id in job_state}
                return completion_times, completed_transfers

        # If there are no active flows, no unfinished jobs, and no pending sends, we are done
        if not running_transfers and not next_unfinished_jobs() and not pending_send_events:
            break

        # 2) Determine next external arrival time (future repair-ready or future send release)
        next_arrival_time = compute_next_arrival_time(current_time)

        # 3) Determine next completion time among active flows under current rates
        next_completion_time: Optional[float] = None
        if running_transfers:
            completion_candidates = []
            for rt in running_transfers.values():
                if rt.current_rate <= 0:
                    completion_times = {job_id: float("inf") for job_id in job_state}
                    return completion_times, completed_transfers
                completion_candidates.append(current_time + (rt.remaining_mb / rt.current_rate))
            next_completion_time = min(completion_candidates)

        # 4) Choose next event time
        candidate_times = [t for t in [next_arrival_time, next_completion_time] if t is not None]

        if not candidate_times:
            break

        next_time = min(candidate_times)

        # 5) Advance all currently running transfers up to next_time
        delta_t = next_time - current_time
        if delta_t < -EPS:
            raise RuntimeError("Negative time advance encountered in simulator.")

        _advance_running_transfers(running_transfers, delta_t)
        current_time = next_time

        # 6) Complete all transfers that finished at current_time
        complete_flows_at_time(current_time)

        # 7) If completions changed the active set, recompute rates immediately before next loop step
        #    New arrivals at exactly current_time will be processed at the top of the next iteration.
        if running_transfers:
            ok = _recompute_running_rates(
                running_transfers=running_transfers,
                current_time=current_time,
                bandwidth_matrix=bandwidth_matrix,
                incoming_bandwidths=incoming_bandwidths,
                outgoing_bandwidths=outgoing_bandwidths,
                background_transfers=background_transfers,
            )
            if not ok:
                completion_times = {job_id: float("inf") for job_id in job_state}
                return completion_times, completed_transfers

    completion_times = {
        job_id: st["completion_time"]
        for job_id, st in job_state.items()
    }

    return completion_times, completed_transfers