"""Fetch the immutable FNO paper datasets into ``data/official``.

The large payloads are deliberately absent from Git.  This login-node command
streams each source to a temporary file, verifies SHA-256 before publishing it,
and writes a machine-readable source receipt beside the cached files.

Examples
--------
    python scripts/fetch_official_data.py --dataset darcy
    python scripts/fetch_official_data.py --dataset burgers
    python scripts/fetch_official_data.py --dataset all
"""

from __future__ import annotations

import argparse
import hashlib
import http.cookiejar
import json
import os
import re
import sys
import tempfile
import urllib.parse
import urllib.request
import zipfile
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, BinaryIO

PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

ARTIFACTS: dict[str, dict[str, Any]] = {
    "darcy_train": {
        "dataset": "darcy",
        "filename": "piececonst_r421_N1024_smooth1.mat",
        "url": ("https://drive.google.com/uc?export=download&id=1Z1uxG9R8AdAGJprG5STcphysjm56_0Jf"),
        "archive_filename": "Darcy_421.zip",
        "archive_size": 3_347_104_748,
        "sha256": "c8b1fd73a8bae85aa48afeb1fabd01204a03debe8e208524b72f615e13d2f664",
        "sha256_source": (
            "https://huggingface.co/datasets/kmario23/standard-pde-benchmark/raw/"
            "8bc406b4d2e6c83228d3831949f90ffaf5cbecf8/darcy/"
            "piececonst_r421_N1024_smooth1.mat"
        ),
        "size": 1_692_307_453,
        "source": "neuraloperator/physics_informed official data release",
    },
    "darcy_test": {
        "dataset": "darcy",
        "filename": "piececonst_r421_N1024_smooth2.mat",
        "url": ("https://drive.google.com/uc?export=download&id=1Z1uxG9R8AdAGJprG5STcphysjm56_0Jf"),
        "archive_filename": "Darcy_421.zip",
        "archive_size": 3_347_104_748,
        "sha256": "c6522cf6cb3a8c4818268b2b07464a85e55ecd7206a23b4b1ac435bfae2e3eb5",
        "sha256_source": (
            "https://huggingface.co/datasets/kmario23/standard-pde-benchmark/raw/"
            "8bc406b4d2e6c83228d3831949f90ffaf5cbecf8/darcy/"
            "piececonst_r421_N1024_smooth2.mat"
        ),
        "size": 1_692_748_750,
        "source": "neuraloperator/physics_informed official data release",
    },
    "burgers": {
        "dataset": "burgers",
        "filename": "burgers_data_R10.mat",
        "url": ("https://drive.google.com/uc?export=download&id=16a8od4vidbiNR3WtaBPCSZ0T3moxjhYe"),
        "archive_filename": "Burgers_R10.zip",
        "archive_sha256": "9cbbe5070556c777b1ba3bacd49da5c36ea8ed138ba51b6ee76a24b971066ecd",
        "archive_sha256_source": (
            "https://github.com/SciML/NeuralOperators.jl/blob/"
            "9abb5d25e2c569506674e77e1e452861280799fc/"
            "docs/src/tutorials/burgers_fno.md#L27-L30"
        ),
        "archive_size": 644_624_331,
        "sha256": "d1a0456776255a4bd841dbc18951d3f468266d945d96e24ae531a12f18bb5a1a",
        "sha256_source": (
            "https://huggingface.co/datasets/LDA1020/muTransfer-FNO-data/raw/"
            "495c3a30ab1fb3bd9cba097b5e7ec1e4ea8d1efe/burgers/"
            "burgers_data_R10.mat"
        ),
        "size": 644_427_710,
        "source": "zongyi-li/fourier_neural_operator official Google Drive release",
    },
}


def sha256_file(path: Path, chunk_size: int = 8 * 1024 * 1024) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(chunk_size), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _google_drive_confirmation(opener: urllib.request.OpenerDirector, url: str) -> Any:
    """Resolve Drive's large-file warning form without third-party packages."""
    response = opener.open(url)
    content_type = response.headers.get_content_type()
    if content_type != "text/html":
        return response
    body = response.read().decode("utf-8", errors="replace")
    response.close()
    action = re.search(r'<form[^>]+action="([^"]+)"', body)
    hidden = re.findall(
        r'<input[^>]+type="hidden"[^>]+name="([^"]+)"[^>]+value="([^"]*)"',
        body,
    )
    if action is None or not hidden:
        raise RuntimeError("Google Drive returned HTML without a download confirmation form")
    query = urllib.parse.urlencode(dict(hidden))
    return opener.open(f"{action.group(1)}?{query}")


def _open_url(url: str) -> Any:
    opener = urllib.request.build_opener(
        urllib.request.HTTPCookieProcessor(http.cookiejar.CookieJar())
    )
    opener.addheaders = [("User-Agent", "learning-pdes-official-data/1.0")]
    if urllib.parse.urlparse(url).netloc == "drive.google.com":
        return _google_drive_confirmation(opener, url)
    return opener.open(url)


def _stream_to_file(
    response: BinaryIO,
    destination: Path,
    *,
    chunk_size: int,
) -> tuple[str, int]:
    digest = hashlib.sha256()
    n_bytes = 0
    next_report = 256 * 1024 * 1024
    with destination.open("wb") as handle:
        while True:
            chunk = response.read(chunk_size)
            if not chunk:
                break
            handle.write(chunk)
            digest.update(chunk)
            n_bytes += len(chunk)
            if n_bytes >= next_report:
                print(f"  received {n_bytes / (1024**3):.2f} GiB", flush=True)
                next_report += 256 * 1024 * 1024
        handle.flush()
        os.fsync(handle.fileno())
    return digest.hexdigest(), n_bytes


def _verified_existing(path: Path, expected: str, expected_size: int) -> bool:
    if not path.is_file():
        return False
    if path.stat().st_size != expected_size:
        return False
    return sha256_file(path) == expected


def _download_direct(
    artifact: dict[str, Any],
    output_dir: Path,
    *,
    force: bool,
    chunk_size: int,
) -> dict[str, Any]:
    destination = output_dir / artifact["filename"]
    if _verified_existing(destination, artifact["sha256"], artifact["size"]):
        print(f"Verified cached {destination}")
        return {"status": "cached", **artifact}
    if destination.exists() and not force:
        raise RuntimeError(
            f"Existing file failed size/SHA-256 validation: {destination}. "
            "Remove it or pass --force to replace it."
        )

    print(f"Downloading {artifact['url']}")
    response = _open_url(artifact["url"])
    try:
        with tempfile.NamedTemporaryFile(
            dir=output_dir, prefix=f".{artifact['filename']}.", delete=False
        ) as handle:
            temporary = Path(handle.name)
        digest, n_bytes = _stream_to_file(response, temporary, chunk_size=chunk_size)
    finally:
        response.close()
    try:
        if digest != artifact["sha256"] or n_bytes != artifact["size"]:
            raise RuntimeError(
                f"Downloaded {artifact['filename']} failed validation: "
                f"sha256={digest}, bytes={n_bytes}; expected "
                f"{artifact['sha256']}, {artifact['size']}."
            )
        os.replace(temporary, destination)
    finally:
        temporary.unlink(missing_ok=True)
    return {"status": "downloaded", **artifact}


def _extract_verified_member(
    archive: Path,
    artifact: dict[str, Any],
    output_dir: Path,
    *,
    force: bool,
    chunk_size: int,
) -> dict[str, Any]:
    destination = output_dir / artifact["filename"]
    if _verified_existing(destination, artifact["sha256"], artifact["size"]):
        print(f"Verified cached {destination}")
        return {"status": "cached", **artifact}
    if destination.exists() and not force:
        raise RuntimeError(
            f"Existing file failed size/SHA-256 validation: {destination}. "
            "Remove it or pass --force to replace it."
        )

    with zipfile.ZipFile(archive) as zipped:
        matches = [
            info
            for info in zipped.infolist()
            if Path(info.filename).name == artifact["filename"] and not info.is_dir()
        ]
        if len(matches) != 1:
            raise RuntimeError(
                f"Expected exactly one {artifact['filename']} in {archive}, found {len(matches)}"
            )
        with (
            zipped.open(matches[0]) as source,
            tempfile.NamedTemporaryFile(
                dir=output_dir, prefix=f".{artifact['filename']}.", delete=False
            ) as handle,
        ):
            temporary = Path(handle.name)
            digest = hashlib.sha256()
            n_bytes = 0
            for chunk in iter(lambda: source.read(chunk_size), b""):
                handle.write(chunk)
                digest.update(chunk)
                n_bytes += len(chunk)
            handle.flush()
            os.fsync(handle.fileno())
    try:
        if digest.hexdigest() != artifact["sha256"] or n_bytes != artifact["size"]:
            raise RuntimeError(
                f"Extracted {artifact['filename']} failed validation: "
                f"sha256={digest.hexdigest()}, bytes={n_bytes}."
            )
        os.replace(temporary, destination)
    finally:
        temporary.unlink(missing_ok=True)
    return {"status": "downloaded", **artifact}


def _download_archive(
    artifact: dict[str, Any],
    output_dir: Path,
    *,
    force: bool,
    keep_archive: bool,
    chunk_size: int,
) -> dict[str, Any]:
    destination = output_dir / artifact["filename"]
    if _verified_existing(destination, artifact["sha256"], artifact["size"]):
        print(f"Verified cached {destination}")
        return {"status": "cached", **artifact}
    if destination.exists() and not force:
        raise RuntimeError(
            f"Existing file failed size/SHA-256 validation: {destination}. "
            "Remove it or pass --force to replace it."
        )

    archive = output_dir / artifact["archive_filename"]
    archive_sha256 = artifact.get("archive_sha256")
    archive_valid = archive.is_file() and archive.stat().st_size == artifact["archive_size"]
    if archive_valid and archive_sha256:
        archive_valid = sha256_file(archive) == archive_sha256
    elif archive_valid and force:
        # Darcy's first-party publisher supplied an archive byte count but no
        # archive digest. ``--force`` must still be able to repair a retained,
        # same-size archive whose member verification previously failed.
        archive_valid = False
    if not archive_valid:
        if archive.exists() and not force:
            raise RuntimeError(
                f"Existing archive failed validation: {archive}. "
                "Remove it or pass --force to replace it."
            )
        print(f"Downloading {artifact['url']}")
        response = _open_url(artifact["url"])
        try:
            with tempfile.NamedTemporaryFile(
                dir=output_dir, prefix=f".{archive.name}.", delete=False
            ) as handle:
                temporary = Path(handle.name)
            digest, n_bytes = _stream_to_file(response, temporary, chunk_size=chunk_size)
        finally:
            response.close()
        try:
            if n_bytes != artifact["archive_size"] or (
                archive_sha256 is not None and digest != archive_sha256
            ):
                raise RuntimeError(
                    f"Archive failed validation: sha256={digest}, bytes={n_bytes}; "
                    f"expected {archive_sha256 or 'publisher did not supply one'}, "
                    f"{artifact['archive_size']}."
                )
            os.replace(temporary, archive)
        finally:
            temporary.unlink(missing_ok=True)

    receipt = _extract_verified_member(
        archive,
        artifact,
        output_dir,
        force=force,
        chunk_size=chunk_size,
    )
    if not keep_archive:
        archive.unlink(missing_ok=True)
    return receipt


def fetch(
    dataset: str,
    output_dir: Path,
    *,
    force: bool = False,
    keep_archive: bool = False,
    chunk_size: int = 8 * 1024 * 1024,
) -> list[dict[str, Any]]:
    output_dir.mkdir(parents=True, exist_ok=True)
    selected = [
        artifact
        for artifact in ARTIFACTS.values()
        if dataset == "all" or artifact["dataset"] == dataset
    ]
    receipts: list[dict[str, Any]] = []
    for index, artifact in enumerate(selected):
        if "archive_filename" in artifact:
            same_archive_remains = any(
                later.get("archive_filename") == artifact["archive_filename"]
                for later in selected[index + 1 :]
            )
            receipt = _download_archive(
                artifact,
                output_dir,
                force=force,
                keep_archive=keep_archive or same_archive_remains,
                chunk_size=chunk_size,
            )
        else:
            receipt = _download_direct(
                artifact,
                output_dir,
                force=force,
                chunk_size=chunk_size,
            )
        receipts.append(receipt)
    return receipts


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset", choices=["all", "darcy", "burgers"], default="all")
    parser.add_argument("--output-dir", type=Path, default=Path("data/official"))
    parser.add_argument("--force", action="store_true")
    parser.add_argument("--keep-archive", action="store_true")
    parser.add_argument("--chunk-size-mb", type=int, default=8)
    args = parser.parse_args(argv)
    if args.chunk_size_mb < 1:
        parser.error("--chunk-size-mb must be positive")

    receipts = fetch(
        args.dataset,
        args.output_dir,
        force=args.force,
        keep_archive=args.keep_archive,
        chunk_size=args.chunk_size_mb * 1024 * 1024,
    )
    payload = {
        "schema_version": 1,
        "retrieved_at": datetime.now(timezone.utc).isoformat(),
        "artifacts": receipts,
    }
    manifest = args.output_dir / "sources.json"
    with tempfile.NamedTemporaryFile(
        mode="w", encoding="utf-8", dir=args.output_dir, prefix=".sources.", delete=False
    ) as handle:
        json.dump(payload, handle, indent=2, sort_keys=True)
        handle.write("\n")
        temporary = Path(handle.name)
    try:
        os.replace(temporary, manifest)
    finally:
        temporary.unlink(missing_ok=True)
    print(f"Wrote source receipt to {manifest}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
