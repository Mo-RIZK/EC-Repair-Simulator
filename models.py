from dataclasses import dataclass, field
from typing import Dict, List, Set, Tuple, Optional


@dataclass
class Shard:
    peer: str
    index: int
    capacity: int
    elements: Set[str] = field(default_factory=set)
    stripe: Optional[int] = None


@dataclass
class SystemState:
    peers: Dict[str, List[Shard]]
    peer_elements: Dict[str, Set[str]]
    element_to_peers: Dict[str, Set[str]]
    universe_1: List[str]
    arranged_universe: List[str]
    bandwidth_matrix: Dict[Tuple[str, str], float]
    incoming_bandwidths: Dict[str, float]
    outgoing_bandwidths: Dict[str, float]
    stripes: Dict[int, List[Tuple[str, int]]] = field(default_factory=dict)


@dataclass
class RepairResult:
    failed_peer: str
    min_repairing_peer_traffic: float
    max_repairing_peer_traffic: float
    overall_repair_traffic: float
    overall_traffic_in: float
    overall_traffic_out: float
    overall_storage_saved: float
    total_repair_time: float
    max_contributor: str
    min_contributor: str
    total_max_helper_traffic: float
    total_min_helper_traffic: float

    storage_before_repair: float = 0.0
    storage_after_repair: float = 0.0
    storage_saved_after_repair: float = 0.0
    peer_storage_before: str = ""
    peer_storage_after: str = ""
    shard_download_times: str = ""
    shard_send_times: str = ""


@dataclass
class SimilarityShardSim:
    shard: object
    preferred_peer: str
    matches: Set[str]
    similarity_local: int
    total_cids: int