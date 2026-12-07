import random
from typing import List


class FailureManager:
    def __init__(self, strategy: str = "random"):
        self.strategy = strategy

    def select_failed_peer(self, peer_list: List[str]) -> str:
        if not peer_list:
            raise ValueError("No peers available")

        if self.strategy == "random":
            return random.choice(peer_list)

        if self.strategy == "first":
            return sorted(peer_list)[0]

        if self.strategy == "last":
            return sorted(peer_list)[-1]

        raise ValueError(f"Unknown failure strategy: {self.strategy}")
