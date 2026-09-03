#!/usr/bin/env python3
"""Append raw Slurm evidence for non-manifest jobs such as DDP scaling."""

from __future__ import annotations

import argparse
import subprocess
from datetime import datetime, timezone
from pathlib import Path


def _tail(path: Path, lines: int) -> str:
    try:
        return "\n".join(path.read_text(encoding="utf-8", errors="replace").splitlines()[-lines:])
    except FileNotFoundError:
        return f"[missing stderr log: {path}]"


def format_record(
    *,
    experiment: str,
    index: str,
    job_id: str,
    classification: str,
    partition: str,
    qos: str,
    raw_sacct: str,
    stderr_path: Path,
    stderr_tail: str,
) -> str:
    return (
        f"\n## External Slurm failure: {experiment} / {index}\n\n"
        f"- Recorded: {datetime.now(timezone.utc).isoformat()}\n"
        f"- Slurm job: `{job_id}`\n"
        f"- Partition/QOS: `{partition}` / `{qos}`\n"
        f"- Classification: `{classification}`\n"
        f"- stderr: `{stderr_path}`\n\n"
        f"sacct 原文：\n```text\n{raw_sacct.rstrip()}\n```\n\n"
        f"stderr 尾部：\n```text\n{stderr_tail}\n```\n"
    )


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--experiment", required=True)
    parser.add_argument("--index", required=True, help="logical label, e.g. g1_seed0")
    parser.add_argument("--job-id", required=True)
    parser.add_argument("--stderr", type=Path, required=True)
    parser.add_argument("--classification", choices=["OOM", "TIMEOUT", "OTHER"], required=True)
    parser.add_argument("--partition", default="gpu")
    parser.add_argument("--qos", default="normal")
    parser.add_argument("--tail-lines", type=int, default=50)
    parser.add_argument("--failure-notes", type=Path, default=Path("artifacts/run_events.md"))
    args = parser.parse_args(argv)
    if args.tail_lines < 1:
        parser.error("--tail-lines must be positive")

    command = [
        "sacct",
        "-X",
        "-j",
        args.job_id,
        "--format=JobID,State,ExitCode,Elapsed,NodeList",
        "-P",
    ]
    completed = subprocess.run(command, capture_output=True, text=True, check=False)
    if completed.returncode:
        raise SystemExit(f"sacct failed: {completed.stderr.strip()}")
    record = format_record(
        experiment=args.experiment,
        index=args.index,
        job_id=args.job_id,
        classification=args.classification,
        partition=args.partition,
        qos=args.qos,
        raw_sacct=completed.stdout or "[no sacct rows returned]",
        stderr_path=args.stderr,
        stderr_tail=_tail(args.stderr, args.tail_lines),
    )
    args.failure_notes.parent.mkdir(parents=True, exist_ok=True)
    with open(args.failure_notes, "a", encoding="utf-8") as handle:
        handle.write(record)
    print(f"Appended raw failure evidence to {args.failure_notes}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
