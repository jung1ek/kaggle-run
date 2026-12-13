"""Kaggle runner for executing scripts on Kaggle's GPU platform.
This module provides a high-level interface for packaging a local Python project,
uploading it to Kaggle, executing it on their GPU platform, and downloading the outputs.
The `KaggleRunner` class encapsulates the entire workflow, including packaging the project,
creating a launcher script, generating metadata, uploading the project, monitoring its execution,
and downloading the outputs. It leverages the `KaggleClient` class for interacting with
Kaggle's command-line tool and the `create_launcher` function for generating the launcher script.
The `run` method of the `KaggleRunner` class orchestrates the entire process, providing a seamless experience for running local Python projects on Kaggle's GPU platform.
"""

import json
import re
from pathlib import Path

from .kaggle import KaggleClient
from .launcher import create_launcher
from .project import package_project


class KaggleRunner:

    def __init__(
        self,
        script,
        script_args,
        gpu,
        timeout,
        output,
        download,
    ):

        self.script = Path(script).resolve()

        self.script_args = script_args

        self.gpu = gpu

        self.timeout = timeout

        self.output = Path(output)

        self.download = download

        self.kaggle = KaggleClient()

    # -----------------------------------------------------
    # Kernel naming
    # -----------------------------------------------------

    def create_kernel_id(
        self,
        project_dir,
    ):

        slug = project_dir.name.lower()

        slug = slug.replace(
            "_",
            "-",
        )

        slug = slug.replace(
            " ",
            "-",
        )

        slug = re.sub(
            r"[^a-z0-9-]",
            "",
            slug,
        )

        return f"kaggle-run-{slug}"

    # -----------------------------------------------------
    # Metadata
    # -----------------------------------------------------

    def create_metadata(
        self,
        kernel_id,
        dataset_sources=None,
    ):

        metadata = {
            "id": f"{self.kaggle.username}/{kernel_id}",
            "title": kernel_id,
            "code_file": "__kaggle_run__.py",
            "language": "python",
            "kernel_type": "script",
            "is_private": "true",
            "enable_gpu": "true" if self.gpu else "false",
            "enable_tpu": "false",
            "enable_internet": "true",
            "dataset_sources": list(dataset_sources or []),
            "competition_sources": [],
            "kernel_sources": [],
            "model_sources": [],
        }
        return metadata

    # -----------------------------------------------------
    # Write metadata
    # -----------------------------------------------------

    def write_metadata(
        self,
        staging_dir,
        metadata,
    ):

        metadata_path = staging_dir / "kernel-metadata.json"

        metadata_path.write_text(
            json.dumps(
                metadata,
                indent=2,
            ),
            encoding="utf-8",
        )

        return metadata_path

    # -----------------------------------------------------
    # Find kernel after upload
    # -----------------------------------------------------

    def find_kernel(
        self,
        kernel_id,
        retries=15,
        delay=2,
    ):

        # The ref is deterministic from metadata; prefer it to avoid search-index lag.
        expected_ref = f"{self.kaggle.username}/{kernel_id}"

        print()
        print("Finding Kaggle kernel...")

        import time

        for _ in range(retries):
            kernel_ref = self.kaggle.get_kernel_ref(kernel_id)
            if kernel_ref:
                print(f"Kernel: {kernel_ref}")
                return kernel_ref
            # Fallback: accept the deterministic ref once status is queryable.
            status = self.kaggle.get_status(expected_ref, quiet=True)
            if status != "UNKNOWN":
                print(f"Kernel: {expected_ref}")
                return expected_ref
            time.sleep(delay)

        print(f"Kernel: {expected_ref}")
        return expected_ref

    # -----------------------------------------------------
    # Main workflow
    # -----------------------------------------------------

    def create_dataset_metadata(self, dataset_id, title):
        return {
            "title": title,
            "id": dataset_id,
            "licenses": [{"name": "CC0-1.0"}],
        }

    def prepare_dataset_staging(self, project, kernel_id):
        dataset_dir = project["temp_dir"] / "dataset"
        dataset_dir.mkdir(parents=True, exist_ok=True)
        (dataset_dir / "project.tar.gz").write_bytes(project["archive"].read_bytes())
        dataset_id = f"{self.kaggle.username}/{kernel_id}-data"
        dataset_title = f"{kernel_id}-data"
        metadata = self.create_dataset_metadata(dataset_id, dataset_title)
        (dataset_dir / "dataset-metadata.json").write_text(
            json.dumps(metadata, indent=2),
            encoding="utf-8",
        )
        return dataset_dir, dataset_id

    def run(self):

        # -----------------------------------------------
        # Package local project
        # -----------------------------------------------

        project = package_project(self.script)

        project_dir = project["project_dir"]

        kernel_id = self.create_kernel_id(project_dir)

        print()
        print("======================================")
        print(" Kaggle Remote Runner")
        print("======================================")
        print(f"Project:    {project_dir}")
        print(f"Script:     " f"{project['script_name']}")
        print(f"Accel:      {self.gpu or 'CPU'}")
        print(f"Timeout:    {self.timeout}s")
        print()

        # -----------------------------------------------
        # Create launcher
        # -----------------------------------------------

        create_launcher(
            project=project,
            script_args=self.script_args,
        )

        archive_size = project["archive"].stat().st_size / 1024 / 1024
        dataset_sources = []
        dataset_dir, dataset_id = self.prepare_dataset_staging(project, kernel_id)
        self.kaggle.push_dataset(dataset_dir, dataset_id)
        dataset_sources = [dataset_id]
        # Keep kernel push small; project archive is mounted via dataset.
        if project["archive"].exists():
            project["archive"].unlink()
        print()
        print("Using dataset-backed project archive:")
        print(f"  {dataset_id}")

        # -----------------------------------------------
        # Create metadata
        # -----------------------------------------------

        metadata = self.create_metadata(
            kernel_id,
            dataset_sources=dataset_sources,
        )

        self.write_metadata(
            project["temp_dir"],
            metadata,
        )

        print()
        print("Staging files:")

        print("  __kaggle_run__.py")
        print("  kernel-metadata.json")
        if dataset_sources:
            print("  project.tar.gz (uploaded as dataset)")
        else:
            print(f"  project.tar.gz " f"({archive_size:.2f} MB)")

        # -----------------------------------------------
        # Upload
        # -----------------------------------------------

        self.kaggle.push(
            staging_dir=project["temp_dir"],
            gpu=self.gpu,
            timeout=self.timeout,
        )

        # -----------------------------------------------
        # Find uploaded kernel
        # -----------------------------------------------

        kernel_ref = self.find_kernel(kernel_id)

        # -----------------------------------------------
        # Wait for completion
        # -----------------------------------------------

        state = self.kaggle.wait_for_completion(kernel_ref)

        # -----------------------------------------------
        # Download outputs
        # -----------------------------------------------

        if self.download:

            self.kaggle.download_output(
                kernel_ref=kernel_ref,
                output_dir=self.output,
            )

        # -----------------------------------------------
        # Final result
        # -----------------------------------------------

        print()
        print("======================================")
        print(" Done")
        print("======================================")

        print(f"Status:  {state}")

        if self.download:
            print(f"Output:  " f"{self.output.resolve()}")

        if state != "COMPLETE":
            raise SystemExit(1)
