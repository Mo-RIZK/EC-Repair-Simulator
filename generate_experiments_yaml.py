"""Generate a Cartesian product of experimental configurations."""
import argparse
import itertools
import yaml

# Edit these lists to define your experimental campaign.
NETWORKS = {
    "HOM": {"upload_mbps": [2000, 2000], "download_ratio": [1, 1], "pairwise_mbps": 2000},
    "HOM10": {"upload_mbps": [10000, 10000], "download_ratio": [1, 1], "pairwise_mbps": 10000},
    **{name: {"upload_mbps": bounds, "download_ratio": [1, 2], "pairwise_mbps": 10000}
       for name, bounds in {"HET1": [80, 250], "HET2": [250, 500],
                            "HET3": [500, 800], "HET4": [80, 800]}.items()},
}
PARAMS = {
    "seed": [10],
    "num_peers": [26],
    "chunks_per_shard": [400],
    "file_count": [50],
    "size_variation": [0],
    "total_mb": [50000],
    "chunk_kb": [256],
    "target_dup": [0],
    "nk": [(10, 4)],
    "environment": ["HOM10"],
    "failure_strategy": ["first"],
    "fixed_peer": ["P0"],
    "shuffle_allocs": [True],
    "strategies": [["Balanced", "SIM_WithoutLoad", "ASC", "APOLLO"]],
}


def generate_experiments():
    experiments = []
    for index, values in enumerate(itertools.product(*PARAMS.values()), 1):
        exp = dict(zip(PARAMS, values))
        exp["n"], exp["k"] = exp.pop("nk")
        exp["name"] = f"exp{index}"
        exp["network"] = dict(NETWORKS[exp["environment"]])
        experiments.append(exp)
    return experiments


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", default="experiments.yaml")
    args = parser.parse_args()
    experiments = generate_experiments()
    with open(args.output, "w") as stream:
        yaml.safe_dump({"experiments": experiments}, stream, sort_keys=False)
    print(f"Generated {len(experiments)} experiments")


if __name__ == "__main__":
    main()
