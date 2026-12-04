"""CLI for the mentor-requested repeated simulation experiment."""

from pathlib import Path
import argparse
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from igt_unlearning.model import IGTModelConfig
from igt_unlearning.simulation_code import RepeatedSimulationConfig, run_repeated_simulation_from_csv


def parse_args():
    p = argparse.ArgumentParser(description=(
        "Calculate MSD and complementary metrics at cumulative simulation checkpoints."
    ))
    p.add_argument("--data", required=True, help="CSV: participant,trial,deck,win,loss")
    p.add_argument("--out", default=str(ROOT / "results"))
    p.add_argument("--checkpoints", type=int, nargs="+", default=[20, 40, 60, 80, 100])
    p.add_argument("--seed", type=int, default=20260905)
    p.add_argument("--expected-participants", type=int, default=None,
                   help="Use 98 for the supplied real-data experiment.")
    p.add_argument("--modes", nargs="+", choices=["baseline", "sharded", "unlearned"],
                   default=["sharded", "unlearned"])
    p.add_argument("--phi", type=float, default=0.1)
    p.add_argument("--loss-aversion", type=float, default=0.0)
    p.add_argument("--utility-alpha", type=float, default=1.0)
    p.add_argument("--consistency-c", type=float, default=0.0)
    p.add_argument("--shard-size", type=int, default=5)
    p.add_argument("--threshold", type=int, default=5)
    return p.parse_args()


def main():
    args = parse_args()
    model = IGTModelConfig(
        phi=args.phi, loss_aversion=args.loss_aversion,
        utility_alpha=args.utility_alpha, consistency_c=args.consistency_c,
        shard_size=args.shard_size, repetition_threshold=args.threshold,
    )
    simulation = RepeatedSimulationConfig(
        checkpoints=tuple(args.checkpoints), seed=args.seed,
        modes=tuple(args.modes), expected_participants=args.expected_participants,
    )
    result = run_repeated_simulation_from_csv(args.data, args.out, model, simulation)
    print("\n=== REPEATED SIMULATION METRICS ===")
    print(result["summary"].to_string(index=False))
    print(f"\nSaved tables and figures under: {args.out}")


if __name__ == "__main__":
    main()
