"""Integrity checks for trusted, repository-owned serialized model artifacts."""

from __future__ import annotations

import hashlib
import hmac
import re
from pathlib import Path


_SHA256 = re.compile(r"^[0-9a-f]{64}$")


class ArtifactIntegrityError(RuntimeError):
    """Raised before deserialization when a model artifact is not allow-listed."""


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def load_checksums(path: Path) -> dict[str, str]:
    """Parse a strict SHA-256 allow-list using the conventional two-column format."""
    checksums: dict[str, str] = {}
    for line_number, raw_line in enumerate(path.read_text(encoding="utf-8").splitlines(), 1):
        line = raw_line.strip()
        if not line or line.startswith("#"):
            continue
        parts = line.split()
        if len(parts) != 2 or not _SHA256.fullmatch(parts[0]):
            raise ArtifactIntegrityError(
                f"Invalid checksum entry at {path}:{line_number}"
            )
        filename = parts[1].removeprefix("*")
        if Path(filename).name != filename:
            raise ArtifactIntegrityError(
                f"Checksum entry must be a filename, not a path: {filename}"
            )
        if filename in checksums:
            raise ArtifactIntegrityError(f"Duplicate checksum entry: {filename}")
        checksums[filename] = parts[0]
    return checksums


def verify_artifact(path: Path, checksum_file: Path | None = None) -> str:
    """Verify a serialized artifact before joblib or torch deserializes it."""
    checksum_path = checksum_file or path.parent / "CHECKSUMS.sha256"
    if not path.is_file():
        raise ArtifactIntegrityError(f"Artifact does not exist: {path}")
    if not checksum_path.is_file():
        raise ArtifactIntegrityError(f"Checksum allow-list does not exist: {checksum_path}")

    expected = load_checksums(checksum_path).get(path.name)
    if expected is None:
        raise ArtifactIntegrityError(f"Artifact is not allow-listed: {path.name}")

    actual = sha256_file(path)
    if not hmac.compare_digest(actual, expected):
        raise ArtifactIntegrityError(
            f"Artifact checksum mismatch for {path.name}: expected {expected}, got {actual}"
        )
    return actual
