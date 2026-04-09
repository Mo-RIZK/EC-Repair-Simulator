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


class RepairModelSelector:
    def __init__(self):
        self.available_models = {
            "balanced": "Balanced",
            "sim_aware_peer": "SIM_Aware_Peer",
            "sim_aware_system": "SIM_Aware_System",
            "sim_aware_system_load_balanced": "SIM_Aware_System_Load_Balanced",
        }

    def select_model(self, model_name: str) -> str:
        key = model_name.lower()
        if key not in self.available_models:
            raise ValueError(f"Unknown repair model: {model_name}")
        return self.available_models[key]