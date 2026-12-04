from pathlib import Path
import argparse
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from igt_unlearning.experiment import run_full_experiment
from igt_unlearning.model import IGTModelConfig


def parse_args():
    p = argparse.ArgumentParser(description="Run IGT selective-unlearning evaluation.")
    p.add_argument("--data", required=True, help="CSV with participant,trial,deck,win,loss")
    p.add_argument("--out", default=str(ROOT / "results"))
    p.add_argument("--phi", type=float, default=0.1)
    p.add_argument("--loss-aversion", type=float, default=0.0)
    p.add_argument("--utility-alpha", type=float, default=1.0)
    p.add_argument("--consistency-c", type=float, default=0.0)
    p.add_argument("--shard-size", type=int, default=5)
    p.add_argument("--threshold", type=int, default=5)
    p.add_argument("--thresholds", type=int, nargs="+", default=[3, 4, 5, 6, 7])
    return p.parse_args()


def main():
    args = parse_args()
    config = IGTModelConfig(
        phi=args.phi,
        loss_aversion=args.loss_aversion,
        utility_alpha=args.utility_alpha,
        consistency_c=args.consistency_c,
        shard_size=args.shard_size,
        repetition_threshold=args.threshold,
    )
    results = run_full_experiment(
        data_path=args.data,
        out_dir=args.out,
        config=config,
        thresholds=args.thresholds,
    )
    print("\n=== SUMMARY ===")
    print(results["summary"].to_string(index=False))
    print("\n=== PAIRED STATISTICAL TESTS ===")
    print(results["statistics"].to_string(index=False))
    print(f"\nSaved outputs under: {args.out}")


if __name__ == "__main__":
    main()
