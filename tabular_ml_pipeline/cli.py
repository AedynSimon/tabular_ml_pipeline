import argparse
from pathlib import Path
import json

from .config import load_config, TrainingConfig
from .trainer import train_and_evaluate


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Tabular ML Pipeline CLI",
    )
    subparsers = parser.add_subparsers(dest="command", required=True)

    # train-from-config
    train_cfg_parser = subparsers.add_parser(
        "train-from-config",
        help="Train a model using a YAML config file.",
    )
    train_cfg_parser.add_argument(
        "--config",
        type=str,
        required=True,
        help="Path to YAML config file.",
    )

    # quick-train (no YAML, just flags)
    quick_train_parser = subparsers.add_parser(
        "quick-train",
        help="Quickly train a model using command-line arguments.",
    )
    quick_train_parser.add_argument("--data-path", type=str, required=True)
    quick_train_parser.add_argument("--target-col", type=str, required=True)
    quick_train_parser.add_argument(
        "--model-name",
        type=str,
        default="random_forest",
        choices=["random_forest", "gradient_boosting"],
    )
    quick_train_parser.add_argument("--test-size", type=float, default=0.2)
    quick_train_parser.add_argument("--n-iter", type=int, default=20)
    quick_train_parser.add_argument(
        "--output-dir", type=str, default="artifacts")

    return parser


def cmd_train_from_config(args: argparse.Namespace) -> None:
    cfg = load_config(args.config)
    summary = train_and_evaluate(cfg)
    print(json.dumps(summary, indent=4))


def cmd_quick_train(args: argparse.Namespace) -> None:
    cfg = TrainingConfig(
        data_path=Path(args.data_path),
        target_col=args.target_col,
        model_name=args.model_name,
        test_size=args.test_size,
        n_iter=args.n_iter,
        output_dir=Path(args.output_dir),
    )
    summary = train_and_evaluate(cfg)
    print(json.dumps(summary, indent=4))


def main() -> None:
    parser = build_parser()
    args = parser.parse_args()

    if args.command == "train-from-config":
        cmd_train_from_config(args)
    elif args.command == "quick-train":
        cmd_quick_train(args)
    else:
        parser.print_help()


if __name__ == "__main__":
    main()
