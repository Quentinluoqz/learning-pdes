"""Network-free integrity tests for the official-data archive fetcher."""

from __future__ import annotations

import hashlib
import io
import zipfile
from pathlib import Path
from typing import Any

import pytest

from scripts import fetch_official_data as fetcher


def _sha256(payload: bytes) -> str:
    return hashlib.sha256(payload).hexdigest()


def _zip_payload(members: dict[str, bytes]) -> bytes:
    buffer = io.BytesIO()
    with zipfile.ZipFile(buffer, mode="w", compression=zipfile.ZIP_STORED) as archive:
        for name, payload in members.items():
            archive.writestr(name, payload)
    return buffer.getvalue()


def _artifact(
    *,
    filename: str,
    member_payload: bytes,
    archive_payload: bytes,
    archive_filename: str = "fixture.zip",
) -> dict[str, Any]:
    return {
        "dataset": "fixture",
        "filename": filename,
        "url": "https://fixture.invalid/official-data.zip",
        "archive_filename": archive_filename,
        "archive_sha256": _sha256(archive_payload),
        "archive_size": len(archive_payload),
        "sha256": _sha256(member_payload),
        "size": len(member_payload),
        "source": "network-free test fixture",
    }


def _unexpected_network(_url: str) -> io.BytesIO:
    raise AssertionError("the fetcher unexpectedly attempted a network request")


def test_fetch_extracts_verified_archive_member_atomically(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    member = b"paper-era-mat-payload"
    archive = _zip_payload({"nested/member.mat": member})
    artifact = _artifact(
        filename="member.mat",
        member_payload=member,
        archive_payload=archive,
    )
    responses: list[io.BytesIO] = []

    def open_fixture(_url: str) -> io.BytesIO:
        response = io.BytesIO(archive)
        responses.append(response)
        return response

    monkeypatch.setattr(fetcher, "ARTIFACTS", {"member": artifact})
    monkeypatch.setattr(fetcher, "_open_url", open_fixture)

    receipts = fetcher.fetch("fixture", tmp_path, chunk_size=3)

    assert receipts[0]["status"] == "downloaded"
    assert (tmp_path / "member.mat").read_bytes() == member
    assert not (tmp_path / "fixture.zip").exists()
    assert responses and responses[0].closed
    assert not list(tmp_path.glob(".member.mat.*"))
    assert not list(tmp_path.glob(".fixture.zip.*"))


@pytest.mark.parametrize("failure", ["archive_sha256", "archive_size"])
def test_fetch_rejects_bad_archive_integrity_before_extraction(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    failure: str,
) -> None:
    member = b"verified-member"
    archive = _zip_payload({"member.mat": member})
    artifact = _artifact(
        filename="member.mat",
        member_payload=member,
        archive_payload=archive,
    )
    if failure == "archive_sha256":
        artifact["archive_sha256"] = "0" * 64
    else:
        artifact["archive_size"] += 1

    monkeypatch.setattr(fetcher, "ARTIFACTS", {"member": artifact})
    monkeypatch.setattr(fetcher, "_open_url", lambda _url: io.BytesIO(archive))

    with pytest.raises(RuntimeError, match="Archive failed validation"):
        fetcher.fetch("fixture", tmp_path, chunk_size=4)

    assert not (tmp_path / "member.mat").exists()
    assert not (tmp_path / "fixture.zip").exists()
    assert not list(tmp_path.glob(".*.zip.*"))


@pytest.mark.parametrize("failure", ["member_sha256", "member_size"])
def test_fetch_rejects_bad_extracted_member_without_publishing_it(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    failure: str,
) -> None:
    member = b"member-integrity-is-independent"
    archive = _zip_payload({"member.mat": member})
    artifact = _artifact(
        filename="member.mat",
        member_payload=member,
        archive_payload=archive,
    )
    if failure == "member_sha256":
        artifact["sha256"] = "f" * 64
    else:
        artifact["size"] += 1

    monkeypatch.setattr(fetcher, "ARTIFACTS", {"member": artifact})
    monkeypatch.setattr(fetcher, "_open_url", lambda _url: io.BytesIO(archive))

    with pytest.raises(RuntimeError, match="Extracted member.mat failed validation"):
        fetcher.fetch("fixture", tmp_path, chunk_size=5)

    assert not (tmp_path / "member.mat").exists()
    assert (tmp_path / "fixture.zip").read_bytes() == archive
    assert not list(tmp_path.glob(".member.mat.*"))


def test_fetch_uses_verified_destination_cache_without_archive_or_network(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    member = b"already-verified-member"
    archive = _zip_payload({"member.mat": member})
    artifact = _artifact(
        filename="member.mat",
        member_payload=member,
        archive_payload=archive,
    )
    (tmp_path / "member.mat").write_bytes(member)
    monkeypatch.setattr(fetcher, "ARTIFACTS", {"member": artifact})
    monkeypatch.setattr(fetcher, "_open_url", _unexpected_network)

    receipts = fetcher.fetch("fixture", tmp_path)

    assert receipts[0]["status"] == "cached"
    assert (tmp_path / "member.mat").read_bytes() == member
    assert not (tmp_path / "fixture.zip").exists()


def test_fetch_uses_verified_archive_cache_without_network(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    member = b"member-from-cached-archive"
    archive = _zip_payload({"member.mat": member})
    artifact = _artifact(
        filename="member.mat",
        member_payload=member,
        archive_payload=archive,
    )
    (tmp_path / "fixture.zip").write_bytes(archive)
    monkeypatch.setattr(fetcher, "ARTIFACTS", {"member": artifact})
    monkeypatch.setattr(fetcher, "_open_url", _unexpected_network)

    receipts = fetcher.fetch("fixture", tmp_path, keep_archive=True, chunk_size=7)

    assert receipts[0]["status"] == "downloaded"
    assert (tmp_path / "member.mat").read_bytes() == member
    assert (tmp_path / "fixture.zip").read_bytes() == archive


def test_force_replaces_same_size_archive_when_publisher_has_no_archive_hash(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    member = b"member-from-repaired-archive"
    archive = _zip_payload({"member.mat": member})
    corrupt = bytearray(archive)
    corrupt[-1] ^= 1
    artifact = _artifact(
        filename="member.mat",
        member_payload=member,
        archive_payload=archive,
    )
    artifact.pop("archive_sha256")
    (tmp_path / "fixture.zip").write_bytes(corrupt)
    calls: list[str] = []

    def open_fixture(url: str) -> io.BytesIO:
        calls.append(url)
        return io.BytesIO(archive)

    monkeypatch.setattr(fetcher, "ARTIFACTS", {"member": artifact})
    monkeypatch.setattr(fetcher, "_open_url", open_fixture)

    receipts = fetcher.fetch("fixture", tmp_path, force=True, keep_archive=True)

    assert receipts[0]["status"] == "downloaded"
    assert calls == ["https://fixture.invalid/official-data.zip"]
    assert (tmp_path / "member.mat").read_bytes() == member
    assert (tmp_path / "fixture.zip").read_bytes() == archive


def test_fetch_downloads_shared_archive_once_and_removes_it_after_last_member(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    train = b"darcy-train-member"
    test = b"darcy-test-member"
    archive = _zip_payload(
        {
            "release/piececonst_train.mat": train,
            "release/piececonst_test.mat": test,
        }
    )
    artifacts = {
        "train": _artifact(
            filename="piececonst_train.mat",
            member_payload=train,
            archive_payload=archive,
            archive_filename="shared.zip",
        ),
        "test": _artifact(
            filename="piececonst_test.mat",
            member_payload=test,
            archive_payload=archive,
            archive_filename="shared.zip",
        ),
    }
    calls: list[str] = []

    def open_fixture(url: str) -> io.BytesIO:
        calls.append(url)
        return io.BytesIO(archive)

    monkeypatch.setattr(fetcher, "ARTIFACTS", artifacts)
    monkeypatch.setattr(fetcher, "_open_url", open_fixture)

    receipts = fetcher.fetch("fixture", tmp_path, chunk_size=2)

    assert [receipt["status"] for receipt in receipts] == ["downloaded", "downloaded"]
    assert calls == ["https://fixture.invalid/official-data.zip"]
    assert (tmp_path / "piececonst_train.mat").read_bytes() == train
    assert (tmp_path / "piececonst_test.mat").read_bytes() == test
    assert not (tmp_path / "shared.zip").exists()
