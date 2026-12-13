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
import threading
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
        echo=True,
    ):
        command = self._resolve_command(command)
        if echo:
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
        search_lower = search.lower()
        for item in data:
            ref = item.get("ref") or item.get("id") or item.get("kernelRef")
            title = (item.get("title") or "").strip().lower()
            if ref and title == search_lower:
                return ref
        for item in data:
            ref = item.get("ref") or item.get("id") or item.get("kernelRef")
            if ref and str(ref).rstrip("/").lower().endswith("/" + search_lower):
                return ref

        return None

    # -----------------------------------------------------
    # Kernel status
    # -----------------------------------------------------

    def get_status(
        self,
        kernel_ref,
        *,
        quiet=False,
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
            echo=not quiet,
        )

        output = (result.stdout + result.stderr).strip()

        if output and not quiet:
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
            capture=True,
        )
        output = ((result.stdout or "") + (result.stderr or "")).strip()
        if output:
            print(output, flush=True)

        if result.returncode != 0:
            detail = output.splitlines()[-1] if output else "unknown error"
            raise RuntimeError(f"Kaggle upload failed: {detail}")

    def _dataset_create_conflict(self, output):
        combined = (output or "").lower()
        return (
            "already in use" in combined
            or "already exists" in combined
            or "creation error" in combined
            or "409" in combined
        )

    def _wait_dataset_ready(self, slug, timeout=300, interval=5):
        import time as _time

        deadline = _time.time() + timeout
        while _time.time() < deadline:
            result = self.run(
                ["kaggle", "datasets", "status", slug],
                check=False,
                capture=True,
                echo=False,
            )
            output = ((result.stdout or "") + (result.stderr or "")).strip()
            lowered = output.lower()
            if "ready" in lowered:
                return
            _time.sleep(interval)

    def push_dataset(self, dataset_dir, slug):
        print()
        print(f"Uploading project dataset ({slug})...")
        print()

        result = self.run(
            [
                "kaggle",
                "datasets",
                "create",
                "-p",
                str(dataset_dir),
                "-r",
                "zip",
                "-q",
            ],
            check=False,
            capture=True,
        )
        output = ((result.stdout or "") + (result.stderr or "")).strip()

        if result.returncode == 0 and not self._dataset_create_conflict(output):
            if output:
                print(output, flush=True)
            self._wait_dataset_ready(slug)
            return

        # Dataset already exists (Kaggle sometimes exits 0 on slug conflict);
        # upload a new version instead.
        if self._dataset_create_conflict(output):
            result = self.run(
                [
                    "kaggle",
                    "datasets",
                    "version",
                    "-p",
                    str(dataset_dir),
                    "-m",
                    "Update project archive",
                    "-r",
                    "zip",
                    "-q",
                ],
                check=False,
                capture=True,
            )
            output = ((result.stdout or "") + (result.stderr or "")).strip()
            if output:
                print(output, flush=True)
            if result.returncode != 0:
                detail = output.splitlines()[-1] if output else "unknown error"
                raise RuntimeError(f"Kaggle dataset upload failed: {detail}")
            self._wait_dataset_ready(slug)
            return

        if output:
            print(output, flush=True)
        detail = output.splitlines()[-1] if output else "unknown error"
        raise RuntimeError(f"Kaggle dataset upload failed: {detail}")

    # -----------------------------------------------------
    # Follow logs
    # -----------------------------------------------------

    def _is_benign_log_line(self, line):
        stripped = line.strip()
        if not stripped:
            return False
        # Transient log-stream error before the kernel starts.
        if (
            "400 Client Error" in line
            and "kernels/logs/stream" in line
        ):
            return True
        # Warnings emitted by Kaggle's bundled mistune/nbconvert, not our code.
        if "SyntaxWarning: invalid escape sequence" in line:
            return True
        if "cells[i][c] = re.sub" in line:
            return True
        if "text = re.sub(r'_', '\\_', text)" in line:
            return True
        return False

    def follow_logs(
        self,
        kernel_ref,
        stop_event=None,
    ):

        print()
        print("======================================")
        print(" Kaggle logs")
        print("======================================")
        print()

        command = self._resolve_command(
            [
                "kaggle",
                "kernels",
                "logs",
                kernel_ref,
                "--follow",
            ]
        )

        def _run():
            delay = 2
            printed_any = False
            while not (stop_event and stop_event.is_set()):
                try:
                    proc = subprocess.Popen(
                        command,
                        stdout=subprocess.PIPE,
                        stderr=subprocess.STDOUT,
                        text=True,
                        bufsize=1,
                    )
                except Exception:
                    time.sleep(delay)
                    delay = min(delay * 2, 15)
                    continue
                try:
                    assert proc.stdout is not None
                    for line in proc.stdout:
                        if stop_event and stop_event.is_set():
                            break
                        if self._is_benign_log_line(line):
                            continue
                        printed_any = True
                        print(line, end="", flush=True)
                finally:
                    if proc.poll() is None:
                        proc.terminate()
                        try:
                            proc.wait(timeout=2)
                        except subprocess.TimeoutExpired:
                            proc.kill()
                    else:
                        proc.wait()
                if stop_event and stop_event.is_set():
                    break
                # If we already streamed logs, don't replay the whole log again.
                if printed_any:
                    break
                # Logs endpoint often returns 400 until run starts; retry quietly.
                time.sleep(delay)
                delay = min(delay * 2, 15)

        thread = threading.Thread(target=_run, daemon=True)
        thread.start()
        return thread

    # -----------------------------------------------------
    # Wait for completion
    # -----------------------------------------------------

    def wait_for_completion(
        self,
        kernel_ref,
        interval=10,
    ):

        stop_event = threading.Event()
        log_thread = self.follow_logs(kernel_ref, stop_event=stop_event)

        state = "UNKNOWN"
        last_state = None

        try:

            while True:

                state = self.get_status(kernel_ref, quiet=True)
                if state != "UNKNOWN" and state != last_state:
                    print(f"Status: {state}", flush=True)
                    last_state = state

                if state in TERMINAL_STATES:
                    break

                time.sleep(interval)

        finally:

            stop_event.set()
            log_thread.join(timeout=5)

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
