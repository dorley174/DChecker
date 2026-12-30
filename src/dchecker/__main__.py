"""Command-line entry point for local experiments."""

import argparse
from pathlib import Path

import joblib

from .experiment import train
from .report import export_csv, predict


def main() -> None:
    parser = argparse.ArgumentParser(prog="python -m dchecker")
    commands = parser.add_subparsers(dest="command", required=True)
    fit = commands.add_parser("train", help="Select and evaluate a model on labeled reviews")
    fit.add_argument("csv", type=Path)
    fit.add_argument("--output", type=Path, default=Path("artifacts"), help="Artifact directory")
    fit.add_argument("--test-size", type=int, help="Target number of held-out rows (default 20%%)")
    fit.add_argument("--seed", type=int, default=42)
    batch = commands.add_parser("predict", help="Export predictions for a review CSV")
    batch.add_argument("csv", type=Path)
    batch.add_argument("--model", type=Path, default=Path("artifacts/model.joblib"))
    batch.add_argument("--output", type=Path, default=Path("artifacts/predictions.csv"))
    args = parser.parse_args()
    try:
        if args.command == "predict":
            if args.output.resolve() in (args.csv.resolve(), args.model.resolve()):
                parser.error("Use a separate output path for the predictions.")
            rows, counts = predict(args.csv, joblib.load(args.model))
            args.output.parent.mkdir(parents=True, exist_ok=True)
            args.output.write_bytes(export_csv(rows))
            print(f"Exported {len(rows)} of {counts['input_rows']} reviews to {args.output}")
            return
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
