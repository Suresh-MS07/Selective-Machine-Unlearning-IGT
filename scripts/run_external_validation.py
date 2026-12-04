from pathlib import Path
import argparse
import sys
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from igt_unlearning.data import load_igt_csv
from igt_unlearning.experiment import run_single_configuration
from igt_unlearning.model import IGTModelConfig


def parse_args():
    p = argparse.ArgumentParser(
        description="Run fixed-parameter validation on primary and external IGT datasets."
    )
    p.add_argument("--primary", required=True)
    p.add_argument("--external", required=True)
    p.add_argument("--out", default=str(ROOT / "results" / "tables" / "external_validation.csv"))
    p.add_argument("--phi", type=float, default=0.1)
    p.add_argument("--loss-aversion", type=float, default=0.0)
    p.add_argument("--utility-alpha", type=float, default=1.0)
    p.add_argument("--consistency-c", type=float, default=0.0)
    p.add_argument("--shard-size", type=int, default=5)
    p.add_argument("--threshold", type=int, default=5)
    return p.parse_args()


def evaluate(label, path, config):
    data = load_igt_csv(path)
    summary, _, _ = run_single_configuration(data, config)
    summary.insert(0, "dataset", label)
    return summary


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

    result = pd.concat(
        [
            evaluate("primary", args.primary, config),
            evaluate("external", args.external, config),
        ],
        ignore_index=True,
    )

    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    result.to_csv(out, index=False)
    print(result.to_string(index=False))
    print(f"\nSaved to {out}")


if __name__ == "__main__":
    main()
