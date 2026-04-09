from system_builder import SystemBuilder
from failure_manager import FailureManager, RepairModelSelector
from simulation_engine import SimulationEngine


def main():
    builder = SystemBuilder(
        num_peers=20,
        num_shards=100,
        chunks_per_shard=50,
        target_dup=0.30,
        replication_tiers=[(0.5, 2), (0.5, 3)],
        min_bandwidth=10.0,
        max_bandwidth=100.0,
        peer_incoming_bandwidth=50.0,
        peer_outgoing_bandwidth=50.0,
        min_chunks_per_shard=10,
        seed=42,
    )

    state = builder.build()
    builder.assign_stripes_random_balanced(state, n=4, k=2)

    failure_manager = FailureManager(strategy="random")
    repair_selector = RepairModelSelector()
    engine = SimulationEngine()

    failed_peer = failure_manager.select_failed_peer(sorted(state.peers.keys()))
    selected_model = repair_selector.select_model("sim_aware_system_load_balanced")

    single_result = engine.run_single_failure(
        state=state,
        failed_peer=failed_peer,
        repair_model_name=selected_model,
        n=4,
        k=2,
    )
    engine.write_results_to_csv([single_result], "single_failure_result.csv")

    all_results = engine.run_all_failures(
        state=state,
        repair_model_name=selected_model,
        n=4,
        k=2,
    )
    engine.write_results_to_csv(all_results, "all_failures_result.csv")


if __name__ == "__main__":
    main()