import argparse

from .runner import KaggleRunner


def build_parser():
    parser = argparse.ArgumentParser(
        description="Run a local Python project on a Kaggle GPU."
    )

    parser.add_argument(
        "script",
        help="Python script to execute",
    )

    parser.add_argument(
        "script_args",
        nargs=argparse.REMAINDER,
        help="Arguments passed to the remote script",
    )

    parser.add_argument(
        "--gpu",
        default="NvidiaTeslaT4",
        help="Kaggle accelerator",
    )

    parser.add_argument(
        "--timeout",
        type=int,
        default=43200,
        help="Maximum runtime in seconds",
    )

    parser.add_argument(
        "--output",
        default="kaggle-output",
        help="Local output directory",
    )

    parser.add_argument(
        "--no-download",
        action="store_true",
        help="Do not download Kaggle outputs",
    )

    return parser


def main():
    parser = build_parser()
    args = parser.parse_args()

    runner = KaggleRunner(
        script=args.script,
        script_args=args.script_args,
        gpu=args.gpu,
        timeout=args.timeout,
        output=args.output,
        download=not args.no_download,
    )

    runner.run()


if __name__ == "__main__":
    main()
