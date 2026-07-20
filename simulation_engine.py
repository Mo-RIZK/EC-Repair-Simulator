import csv
from typing import List

from models import RepairResult, SystemState
from repair_strategies import (
    BalancedStrategy,
    SimAwareSystemStrategy,
    RepairStrategy,
    SimWithoutLoadStrategy,
    #SimilarityInterferenceBalancedStrategy,
    #GlobalSimilarityMinMaxLoadStrategy,
    #GlobalMinMaxParallelSimilarityStrategy,
    #GlobalExactBoardMinMaxStrategy,
    DynamicGlobalMaxMinMostFreeSpaceSendStrategy,
    BalancedFixedFastestSendStrategy,
    SimWithoutLoadFixedFastestSendStrategy,
    SimAwareFixedFastestSendStrategy,
    DynamicGlobalMaxMinFixedFastestSendStrategy,
    DynamicGlobalMaxMinRepairStrategy,
)


class SimulationEngine:
    def __init__(self):
        self.strategies = {
            "Balanced": BalancedStrategy(),
            "SIM_Aware_System": SimAwareSystemStrategy(),
            "SIM_WithoutLoad": SimWithoutLoadStrategy(),
            #"SIM_Global_MinMax_Load": GlobalSimilarityMinMaxLoadStrategy(),
            #"SIM_Global_MinMax_Parallel": GlobalMinMaxParallelSimilarityStrategy(),
            #"Min_Max_Download_No_Interference": GlobalExactBoardMinMaxStrategy(),
            #"SIM_Load_Balance_Threshold": SimilarityInterferenceBalancedStrategy(),
            "BAL_F": BalancedFixedFastestSendStrategy(),
            "SIM_NL_F": SimWithoutLoadFixedFastestSendStrategy(),
            "SIM_F": SimAwareFixedFastestSendStrategy(),
            "MaxMin_F": DynamicGlobalMaxMinFixedFastestSendStrategy(),
            "MaxMinMFS": DynamicGlobalMaxMinMostFreeSpaceSendStrategy(),
            "MaxMinRepairStrategy": DynamicGlobalMaxMinRepairStrategy(),
        }

    def run_single_failure(
        self,
        state: SystemState,
        failed_peer: str,
        repair_model_name: str,
        n: int,
        k: int,
    ) -> RepairResult:
        if repair_model_name not in self.strategies:
            raise ValueError(f"Unknown repair model: {repair_model_name}")

        strategy: RepairStrategy = self.strategies[repair_model_name]
        return strategy.run(state, failed_peer, n, k)

    def run_all_failures(
        self,
        state: SystemState,
        repair_model_name: str,
        n: int,
        k: int,
    ) -> List[RepairResult]:
        results = []
        # consider only the first peer is killed and repair the shards assigned to it
        for failed_peer in sorted(state.peers.keys())[:1]:
        #for failed_peer in sorted(state.peers.keys()):
            result = self.run_single_failure(
                state=state,
                failed_peer=failed_peer,
                repair_model_name=repair_model_name,
                n=n,
                k=k,
            )
            results.append(result)
        return results

    @staticmethod
    def write_results_to_csv(results: List[RepairResult], csv_path: str) -> None:
        rows = [[
            "Repair Peer",
            "Min repairing peer traffic",
            "Max repairing peer traffic",
            "Overall repair traffic",
            "Overall traffic IN",
            "Overall traffic OUT",
            "Avoided Repair Traffic",
            "Storage Before Repair",
            "Storage After Repair",
            "Storage Saved After Repair",
            "Total Repair Time",
            "Max contributor: count",
            "Min contributor: count",
            "Total Max Helper Traffic",
            "Total Min Helper Traffic",
            "Download Time",
            "Send Time",
            "Peer Storage Before",
            "Peer Storage After",
        ]]

        for r in results:
            rows.append([
                r.failed_peer,
                f"{r.min_repairing_peer_traffic:.4f}",
                f"{r.max_repairing_peer_traffic:.4f}",
                f"{r.overall_repair_traffic:.4f}",
                f"{r.overall_traffic_in:.4f}",
                f"{r.overall_traffic_out:.4f}",
                f"{r.overall_storage_saved:.4f}",
                f"{r.storage_before_repair:.4f}",
                f"{r.storage_after_repair:.4f}",
                f"{r.storage_saved_after_repair:.4f}",
                f"{r.total_repair_time:.4f}",
                r.max_contributor,
                r.min_contributor,
                f"{r.total_max_helper_traffic:.4f}",
                f"{r.total_min_helper_traffic:.4f}",
                f"{r.shard_download_times}",
                f"{r.shard_send_times}",
                f"{r.peer_storage_before}",
                f"{r.peer_storage_after}",
            ])

        with open(csv_path, "w", newline="") as f:
            csv.writer(f).writerows(rows)