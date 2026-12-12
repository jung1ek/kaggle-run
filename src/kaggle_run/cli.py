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


def _extract_runner_flags(args):
    """
    argparse.REMAINDER captures runner flags placed after the script.
    Pull out known runner flags for convenience while preserving unknown args.
    """
    script_args = list(args.script_args)
    if script_args[:1] == ["--"]:
        script_args = script_args[1:]

    i = 0
    kept = []
    while i < len(script_args):
        tok = script_args[i]
        if tok == "--cpu":
            args.cpu = True
            i += 1
            continue
        if tok == "--no-download":
            args.no_download = True
            i += 1
            continue
        if tok == "--gpu":
            if i + 1 < len(script_args):
                args.gpu = script_args[i + 1]
                i += 2
            else:
                i += 1
            continue
        if tok.startswith("--gpu="):
            args.gpu = tok.split("=", 1)[1]
            i += 1
            continue
        if tok == "--timeout":
            if i + 1 < len(script_args):
                args.timeout = int(script_args[i + 1])
                i += 2
            else:
                i += 1
            continue
        if tok.startswith("--timeout="):
            args.timeout = int(tok.split("=", 1)[1])
            i += 1
            continue
        if tok == "--output":
            if i + 1 < len(script_args):
                args.output = script_args[i + 1]
                i += 2
            else:
                i += 1
            continue
        if tok.startswith("--output="):
            args.output = tok.split("=", 1)[1]
            i += 1
            continue
        kept.append(tok)
        i += 1

    args.script_args = kept
    return args


def main():
    parser = build_parser()
    args = parser.parse_args()
    args = _extract_runner_flags(args)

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
