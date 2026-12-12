"""
Kaggle client for running kernels on Kaggle's GPU platform.
This module provides a simple interface for interacting with Kaggle's
command-line tool to manage kernels, including uploading projects,
monitoring their status, and downloading outputs.
"""

import json
import os
import shutil
import subprocess
import sys
import time
from pathlib import Path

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

    def _resolve_command(self, command):
        cmd = list(command)
        if not cmd:
            return cmd
        exe = cmd[0]
        if os.path.isabs(exe) or os.sep in exe:
            return cmd
        resolved = shutil.which(exe)
        if resolved:
            cmd[0] = resolved
            return cmd
        # When running via an installed entrypoint, the kaggle CLI is often in the same venv bin.
        if exe == "kaggle":
            candidate = Path(sys.executable).with_name("kaggle")
            if candidate.exists():
                cmd[0] = str(candidate)
        return cmd

    def run(
        self,
        command,
        *,
        check=True,
        capture=False,
    ):
        command = self._resolve_command(command)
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

    def _parse_json_output(self, stdout):
        text = (stdout or "").strip()
        if not text:
            return None
        try:
            return json.loads(text)
        except json.JSONDecodeError:
            pass

        # Kaggle CLI may print warnings before JSON.
        for start_char, end_char in (("[", "]"), ("{", "}")):
            start = text.find(start_char)
            end = text.rfind(end_char)
            if start != -1 and end != -1 and end > start:
                try:
                    return json.loads(text[start : end + 1])
                except json.JSONDecodeError:
                    continue
        return None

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

        data = self._parse_json_output(result.stdout)
        if not data:
            return None
        if isinstance(data, dict):
            # Some CLI versions may wrap results.
            data = data.get("kernels") or data.get("items") or []
        if not isinstance(data, list) or not data:
            return None

        # Prefer exact title/slug match to avoid picking wrong kernel.
        for item in data:
            ref = item.get("ref") or item.get("id") or item.get("kernelRef")
            title = (item.get("title") or "").strip().lower()
            if title == search.lower() and ref:
                return ref
        for item in data:
            ref = item.get("ref") or item.get("id") or item.get("kernelRef")
            if ref and str(ref).rstrip("/").endswith("/" + search):
                return ref

        first = data[0]
        return first.get("ref") or first.get("id") or first.get("kernelRef")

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

        command = [
            "kaggle",
            "kernels",
            "push",
            "-p",
            str(staging_dir),
            "--timeout",
            str(timeout),
        ]
        if gpu:
            command.extend(["--accelerator", gpu])

        result = self.run(
            command,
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
