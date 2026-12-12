"""Kaggle launcher script generator.
This module provides functionality to create a launcher script that can be executed on Kaggle's GPU platform
to run a local Python project. The launcher script reconstructs the project from a base64-encoded archive, installs dependencies, and executes the specified training script with provided arguments.
The launcher script is generated based on the provided project metadata and script arguments.
The generated launcher script is intended to be executed in the Kaggle environment, where it will:
1. Decode the base64-encoded project archive.
2. Extract the project files to the working directory.
3. Install any dependencies specified in a requirements.txt file.
4. Execute the specified training script with the provided arguments.
The launcher script is created in a temporary directory and can be used to run the project on Kaggle's GPU platform.
"""

import base64
from pathlib import Path


def create_launcher(
    project,
    script_args,
):
    """
    Create the Kaggle launcher script.

    The launcher contains the compressed local project
    encoded as base64.
    """

    archive_path = project["archive"]
    temp_dir = project["temp_dir"]
    script_name = project["script_name"]

    archive_b64 = base64.b64encode(archive_path.read_bytes()).decode("ascii")

    launcher_code = generate_launcher_code(
        archive_b64=archive_b64,
        script_name=script_name,
        script_args=script_args,
    )

    launcher_path = temp_dir / "__kaggle_run__.py"

    launcher_path.write_text(
        launcher_code,
        encoding="utf-8",
    )

    return launcher_path


def generate_launcher_code(
    archive_b64,
    script_name,
    script_args,
):
    """
    Generate the Python program that executes on Kaggle.
    """

    return f"""\
import base64
import io
import subprocess
import sys
import tarfile
from pathlib import Path


ARCHIVE = {archive_b64!r}

WORKDIR = Path("/kaggle/working")

SCRIPT_NAME = {script_name!r}

SCRIPT_ARGS = {list(script_args)!r}


def print_header(title):
    print()
    print("======================================")
    print(f" {{title}}")
    print("======================================")
    print()


print_header("Kaggle Remote GPU Runner")


# ---------------------------------------------------------
# Reconstruct project
# ---------------------------------------------------------

print("Reconstructing local project...")
print()

archive = base64.b64decode(
    ARCHIVE
)

with tarfile.open(
    fileobj=io.BytesIO(archive),
    mode="r:gz",
) as tar:

    try:
        tar.extractall(WORKDIR, filter="data")
    except TypeError:
        tar.extractall(WORKDIR)


script = WORKDIR / SCRIPT_NAME


print("Project files:")

for path in WORKDIR.iterdir():

    if path.name != "__kaggle_run__.py":
        print(" ", path)


print()
print("Script:", script)
print()


if not script.exists():

    print(
        "ERROR: script was not reconstructed:"
    )

    print(script)
    print()

    print(
        "Contents of /kaggle/working:"
    )

    for path in WORKDIR.iterdir():
        print(" ", path)

    raise SystemExit(2)


# ---------------------------------------------------------
# Install requirements
# ---------------------------------------------------------

requirements = (
    WORKDIR / "requirements.txt"
)


if requirements.exists():

    print_header(
        "Installing dependencies"
    )

    result = subprocess.run(
        [
            sys.executable,
            "-m",
            "pip",
            "install",
            "-r",
            str(requirements),
        ]
    )

    if result.returncode != 0:

        print(
            "ERROR: pip install failed."
        )

        raise SystemExit(
            result.returncode
        )


# ---------------------------------------------------------
# Execute training script
# ---------------------------------------------------------

print_header(
    "Running training script"
)

cmd = [
    sys.executable,
    str(script),
    *SCRIPT_ARGS,
]

print(
    "Command:",
    " ".join(cmd),
)

print()

result = subprocess.run(
    cmd,
    cwd=str(WORKDIR),
)

raise SystemExit(
    result.returncode
)
"""
