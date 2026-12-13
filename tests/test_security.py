"""Security regression tests for uploads and serialized model artifacts."""

from __future__ import annotations

from io import BytesIO
from pathlib import Path

import pytest
from PIL import Image

from src.data.uploads import UploadValidationError, persist_validated_upload
from src.models.artifact_integrity import (
    ArtifactIntegrityError,
    load_checksums,
    sha256_file,
    verify_artifact,
)


PROJECT_ROOT = Path(__file__).resolve().parents[1]


def _image_bytes(size: tuple[int, int] = (32, 24), image_format: str = "PNG") -> bytes:
    stream = BytesIO()
    Image.new("L", size, color=127).save(stream, format=image_format)
    return stream.getvalue()


def test_all_deployed_serialized_artifacts_match_allow_list() -> None:
    models_dir = PROJECT_ROOT / "results" / "models"
    checksums = load_checksums(models_dir / "CHECKSUMS.sha256")
    assert checksums
    for filename in checksums:
        assert verify_artifact(models_dir / filename) == checksums[filename]


def test_tampered_artifact_is_rejected_before_deserialization(tmp_path: Path) -> None:
    artifact = tmp_path / "model.joblib"
    artifact.write_bytes(b"expected")
    checksum = sha256_file(artifact)
    checksum_file = tmp_path / "CHECKSUMS.sha256"
    checksum_file.write_text(f"{checksum}  {artifact.name}\n", encoding="utf-8")
    artifact.write_bytes(b"tampered")

    with pytest.raises(ArtifactIntegrityError, match="checksum mismatch"):
        verify_artifact(artifact, checksum_file)


def test_safe_upload_uses_content_hash_not_original_filename(tmp_path: Path) -> None:
    payload = _image_bytes()
    output = persist_validated_upload(payload, tmp_path)
    assert output.parent == tmp_path
    assert output.name == f"{sha256_file(output)}.png"
    assert output.read_bytes() == payload


@pytest.mark.parametrize("payload", [b"", b"not an image"])
def test_invalid_upload_is_rejected(tmp_path: Path, payload: bytes) -> None:
    with pytest.raises(UploadValidationError):
        persist_validated_upload(payload, tmp_path)


def test_oversized_upload_is_rejected(tmp_path: Path) -> None:
    with pytest.raises(UploadValidationError, match="exceeds"):
        persist_validated_upload(_image_bytes(), tmp_path, max_bytes=4)


def test_excessive_image_dimensions_are_rejected(tmp_path: Path) -> None:
    with pytest.raises(UploadValidationError, match="dimensions"):
        persist_validated_upload(_image_bytes((100, 100)), tmp_path, max_pixels=9_999)
