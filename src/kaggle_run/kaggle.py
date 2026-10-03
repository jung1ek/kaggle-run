"""
Kaggle client for running kernels on Kaggle's GPU platform.
This module provides a simple interface for interacting with Kaggle's
command-line tool to manage kernels, including uploading projects,
monitoring their status, and downloading outputs.
"""

import json
import os
import subprocess
import time

TERMINAL_STATES = {
    "COMPLETE",
    "ERROR",
    "CANCELLED",
    "FAILED",
}


class KaggleClient:

    def __init__(self):
        self.username = os.environ.get("KAGGLE_USERNAME")

        if not self.username:
            raise RuntimeError(
                "KAGGLE_USERNAME is not set.\n\n"
                "Run:\n"
                '  export KAGGLE_USERNAME="your_kaggle_username"'
            )

    # -----------------------------------------------------
    # Generic command runner
    # -----------------------------------------------------

    def run(
        self,
        command,
        *,
        check=True,
        capture=False,
    ):
        print(
            "+",
            " ".join(map(str, command)),
            flush=True,
        )

        return subprocess.run(
            command,
            check=check,
            text=True,
            capture_output=capture,
        )

    # -----------------------------------------------------
    # Find kernel
    # -----------------------------------------------------

    def get_kernel_ref(
        self,
        search,
    ):
        result = self.run(
            [
                "kaggle",
                "kernels",
                "list",
                "--mine",
                "--search",
                search,
                "--format",
                "json",
            ],
            check=False,
            capture=True,
        )

        if result.returncode != 0:
            return None

        try:
            data = json.loads(result.stdout)

        except json.JSONDecodeError:
            return None

        if not data:
            return None

        return data[0].get("ref") or data[0].get("id")

    # -----------------------------------------------------
    # Kernel status
    # -----------------------------------------------------

    def get_status(
        self,
        kernel_ref,
    ):
        result = self.run(
            [
                "kaggle",
                "kernels",
                "status",
                kernel_ref,
            ],
            check=False,
            capture=True,
        )

        output = (result.stdout + result.stderr).strip()

        if output:
            print(output, flush=True)

        marker = "KernelWorkerStatus."

        if marker in output:

            state = output.split(marker, 1)[1].split('"', 1)[0].strip()

            return state

        return "UNKNOWN"

    # -----------------------------------------------------
    # Push kernel
    # -----------------------------------------------------

    def push(
        self,
        staging_dir,
        gpu,
        timeout,
    ):

        print()
        print("Uploading project to Kaggle...")
        print()

        result = self.run(
            [
                "kaggle",
                "kernels",
                "push",
                "-p",
                str(staging_dir),
                "--accelerator",
                gpu,
                "--timeout",
                str(timeout),
            ],
            check=False,
        )

        if result.returncode != 0:

            raise RuntimeError("Kaggle upload failed.")

    # -----------------------------------------------------
    # Follow logs
    # -----------------------------------------------------

    def follow_logs(
        self,
        kernel_ref,
    ):

        print()
        print("======================================")
        print(" Kaggle GPU logs")
        print("======================================")
        print()

        return subprocess.Popen(
            [
                "kaggle",
                "kernels",
                "logs",
                kernel_ref,
                "--follow",
            ]
        )

    # -----------------------------------------------------
    # Wait for completion
    # -----------------------------------------------------

    def wait_for_completion(
        self,
        kernel_ref,
        interval=10,
    ):

        log_process = self.follow_logs(kernel_ref)

        state = "UNKNOWN"

        try:

            while True:

                state = self.get_status(kernel_ref)

                if state in TERMINAL_STATES:
                    break

                time.sleep(interval)

        finally:

            if log_process.poll() is None:
                log_process.terminate()

        print()
        print("======================================")
        print(f" Final status: {state}")
        print("======================================")

        return state

    # -----------------------------------------------------
    # Download output
    # -----------------------------------------------------

    def download_output(
        self,
        kernel_ref,
        output_dir,
    ):

        output_dir = output_dir.resolve()

        output_dir.mkdir(
            parents=True,
            exist_ok=True,
        )

        print()
        print(f"Downloading outputs → " f"{output_dir}")
        print()

        result = self.run(
            [
                "kaggle",
                "kernels",
                "output",
                kernel_ref,
                "-p",
                str(output_dir),
            ],
            check=False,
        )

        if result.returncode != 0:

            print("WARNING: " "output download failed.")
