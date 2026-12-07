"""Run the experiments specified in a YAML configuration."""
import argparse
from experiment_manager import run_campaign


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", default="experiments.yaml")
    parser.add_argument("--output", default="Results")
    args = parser.parse_args()
    run_campaign(args.config, args.output)


if __name__ == "__main__":
    main()
