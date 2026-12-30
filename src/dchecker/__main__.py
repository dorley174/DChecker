"""Command-line entry point for local experiments."""

import argparse
from pathlib import Path

from .experiment import train


def main() -> None:
    parser = argparse.ArgumentParser(prog="python -m dchecker")
    commands = parser.add_subparsers(dest="command", required=True)
    fit = commands.add_parser("train", help="Select and evaluate a model on labeled reviews")
    fit.add_argument("csv", type=Path)
    fit.add_argument("--output", type=Path, default=Path("artifacts"), help="Artifact directory")
    fit.add_argument("--test-size", type=int, help="Target number of held-out rows (default 20%%)")
    fit.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()
    try:
        metrics = train(args.csv, args.output, test_size=args.test_size, seed=args.seed)
    except (ValueError, OSError) as exc:
        parser.error(str(exc))

    print(f"{len(metrics['development_ids'])} development / {len(metrics['test_ids'])} held out")
    for system in ("model", "baseline"):
        scores = metrics[system]
        print(
            f"{system:8}  macro-F1 {scores['macro_f1']:.3f}  "
            f"share MAE {100 * scores['mae_prop']:.2f} percentage points"
        )
    print(f"Saved model, metrics and review predictions in {args.output}")


if __name__ == "__main__":
    main()
