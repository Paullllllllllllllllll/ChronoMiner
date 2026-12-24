"""The manifests pin every file of common/ and of its tests by SHA-256.

The other tools carry the same files: common/ byte for byte, tests/common/
with their own package name in the imports. A change here must be made in
every copy and both manifests updated with it.
"""

from __future__ import annotations

import hashlib
import json
from pathlib import Path

import pytest

import chronominer.common

COMMON_DIR = Path(chronominer.common.__file__).resolve().parent
TESTS_DIR = Path(__file__).resolve().parent
PACKAGE = COMMON_DIR.parent.name.encode()

FOLDERS = pytest.mark.parametrize(
    "folder", [COMMON_DIR, TESTS_DIR], ids=["common", "tests"]
)


def file_hash(path: Path) -> str:
    """Return the SHA-256 of *path* with LF endings; tests hide the package name."""
    data = path.read_bytes().replace(b"\r\n", b"\n")
    if path.is_relative_to(TESTS_DIR):
        data = data.replace(PACKAGE, b"{package}")
    return hashlib.sha256(data).hexdigest()


def _hashes(folder: Path) -> dict[str, str]:
    return {
        path.relative_to(folder).as_posix(): file_hash(path)
        for path in folder.rglob("*")
        if path.is_file()
        and path.name != "MANIFEST.json"
        and "__pycache__" not in path.parts
    }


@FOLDERS
def test_the_manifest_lists_every_file_with_its_hash(folder: Path) -> None:
    manifest = json.loads((folder / "MANIFEST.json").read_text(encoding="utf-8"))
    assert manifest["algorithm"] == "sha256"
    assert manifest["files"] == _hashes(folder)
