"""Command-line interface for running local Python projects on Kaggle's GPU platform.
This module provides a command-line interface (CLI) for executing local Python projects on Kaggle's
GPU platform. It allows users to specify a Python script, along with any required arguments, and run the project on Kaggle's infrastructure.
The CLI is built using the `argparse` module, which provides a convenient way to define
command-line arguments and options. The CLI accepts various parameters, including the script to execute, script arguments, GPU type, timeout duration, output directory, and an option to skip downloading outputs.
The main function of the CLI is to parse the command-line arguments, create an instance of the
`KaggleRunner` class, and invoke its `run` method to execute the project on Kaggle's GPU platform.
The CLI can be executed directly from the command line, allowing users to easily run their local Python projects on Kaggle without the need for manual packaging or uploading.
"""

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
        help="Kaggle accelerator (default: NvidiaTeslaT4)",
    )

    parser.add_argument(
        "--cpu",
        action="store_true",
        help="Run on CPU (disables GPU accelerator)",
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
        gpu=None if args.cpu else args.gpu,
        timeout=args.timeout,
        output=args.output,
        download=not args.no_download,
    )

    runner.run()


if __name__ == "__main__":
    main()
