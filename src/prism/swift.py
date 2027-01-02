"""Build and run PRISM's small Swift programs, which use the file readers built into macOS."""

import hashlib
import json
import subprocess
from pathlib import Path
from typing import Any

BUILD_DIRECTORY = Path(__file__).resolve().parents[2] / "artifacts"


class CannotRead(ValueError):
    """The file cannot be read. The message is written for the person who chose it."""


def _build(source: Path) -> Path:
    """Compile a program once. A new version of it gets a new name."""
    version = hashlib.sha256(source.read_bytes()).hexdigest()[:12]
    program = BUILD_DIRECTORY / f"{source.stem}-{version}"
    if program.is_file():
        return program
    BUILD_DIRECTORY.mkdir(exist_ok=True)
    unfinished = program.with_suffix(".part")
    try:
        subprocess.run(
            ["swiftc", "-O", str(source), "-o", str(unfinished)], check=True, capture_output=True
        )
    except (OSError, subprocess.CalledProcessError) as error:
        raise RuntimeError(
            "Reading receipts and PDFs needs a Mac with Apple's command line tools. "
            "To install them, run: xcode-select --install"
        ) from error
    return unfinished.replace(program)


def read_with(source: Path, path: Path) -> Any:
    """Run a Swift program on one file and return the JSON it prints."""
    if not path.is_file():
        raise CannotRead(f"There is no file at {path}.")
    try:
        result = subprocess.run(
            [str(_build(source)), str(path)], capture_output=True, text=True, timeout=60
        )
    except subprocess.TimeoutExpired as error:
        raise CannotRead("Reading this file took too long. Try a smaller one.") from error
    if result.returncode != 0:
        lines = result.stderr.strip().splitlines()
        raise CannotRead(lines[-1] if lines else "macOS could not read this file.")
    return json.loads(result.stdout)
