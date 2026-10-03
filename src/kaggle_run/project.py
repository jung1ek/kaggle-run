"""
This module provides functionality to package a Kaggle project for submission.
The project is packaged into a compressed archive, excluding unnecessary files and directories.
The packaged project can then be uploaded to Kaggle for execution on their GPU platform.
The module defines a set of excluded names and path parts to filter out files and directories that should not be included in the Kaggle project archive.
The main function, `package_project`, takes a Python script as input and creates a compressed archive of the project containing that script.
The archive is created in a temporary directory, and the function returns metadata about the packaged project, including the project directory, script name, temporary directory, and archive path.
The module also includes a helper function, `_should_exclude`, to determine whether a file or directory should be excluded from the archive based on its name or path parts.
Additionally, the `_tar_filter` function is used to apply additional filtering when adding files to the archive recursively.
"""

import tarfile
import tempfile
from pathlib import Path

EXCLUDED_NAMES = {
    ".git",
    ".venv",
    "venv",
    "__pycache__",
    ".kaggle-run",
    "kaggle-output",
    "node_modules",
}


EXCLUDED_PATH_PARTS = {
    ".git",
    ".venv",
    "venv",
    "__pycache__",
}


def _should_exclude(path: Path) -> bool:
    """
    Decide whether a file or directory should be excluded
    from the Kaggle project archive.
    """

    if path.name in EXCLUDED_NAMES:
        return True

    return any(part in EXCLUDED_PATH_PARTS for part in path.parts)


def package_project(script):
    """
    Package the project containing the provided script.

    Returns metadata required by the launcher and runner.
    """

    script = Path(script).resolve()

    if not script.exists():
        raise FileNotFoundError(f"Script does not exist: {script}")

    if not script.is_file():
        raise ValueError(f"Script is not a file: {script}")

    if script.suffix != ".py":
        raise ValueError(f"Expected a Python script, got: {script}")

    project_dir = script.parent

    temp_dir = Path(tempfile.mkdtemp(prefix="kaggle-run-"))

    archive_path = temp_dir / "project.tar.gz"

    print()
    print("======================================")
    print(" Packaging project")
    print("======================================")
    print(f"Project: {project_dir}")
    print()

    with tarfile.open(
        archive_path,
        mode="w:gz",
    ) as tar:

        for item in project_dir.iterdir():

            if _should_exclude(item):
                print(f"Skipping: {item.name}")
                continue

            tar.add(
                item,
                arcname=item.name,
                recursive=True,
                filter=_tar_filter,
            )

    size_mb = archive_path.stat().st_size / 1024 / 1024

    print()
    print(f"Archive created: " f"{archive_path}")
    print(f"Archive size: " f"{size_mb:.2f} MB")

    return {
        "project_dir": project_dir,
        "script": script,
        "script_name": script.name,
        "temp_dir": temp_dir,
        "archive": archive_path,
    }


def _tar_filter(info):
    """
    Additional filtering inside recursive tar additions.
    """

    path = Path(info.name)

    if any(part in EXCLUDED_PATH_PARTS for part in path.parts):
        return None

    return info
