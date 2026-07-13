#!/usr/bin/env python3
"""Deterministic structure check for the MWP / ICM + OKF workspace.

Verifies that each numbered stage contains the required Markdown files and
directories, and that STATUS.md frontmatter declares a valid state.

A passing run is machine validation only. It is NOT equivalent to human
release approval (see knowledge/policies/human-review-gate.md).
"""
import argparse
import re
import sys
from pathlib import Path

TEMPLATE_ROOT = Path(__file__).resolve().parent.parent

STAGES = [
    "00_intake", "10_source_collection", "20_normalization", "30_analysis",
    "40_drafting", "50_validation", "60_human_review", "70_release",
    "90_archive",
]
REQUIRED_FILES = ["README.md", "INSTRUCTIONS.md", "CONTRACT.md", "STATUS.md"]
REQUIRED_DIRS = ["inputs", "knowledge", "work", "outputs", "evidence",
                 "scripts", "reviews"]
VALID_STATES = {"NOT_STARTED", "IN_PROGRESS", "AWAITING_HUMAN_REVIEW",
                "REJECTED_RETURNED", "RELEASED_TO_NEXT_STAGE"}


def check_stage(stage: str) -> list:
    errors = []
    stage_dir = TEMPLATE_ROOT / stage
    if not stage_dir.is_dir():
        return [f"{stage}: stage directory missing"]
    for name in REQUIRED_FILES:
        if not (stage_dir / name).is_file():
            errors.append(f"{stage}: missing required file {name}")
    for name in REQUIRED_DIRS:
        if not (stage_dir / name).is_dir():
            errors.append(f"{stage}: missing required directory {name}/")
    status = stage_dir / "STATUS.md"
    if status.is_file():
        text = status.read_text(encoding="utf-8")
        match = re.search(r"^state:\s*(\S+)\s*$", text, re.MULTILINE)
        if not match:
            errors.append(f"{stage}: STATUS.md has no 'state:' field")
        elif match.group(1) not in VALID_STATES:
            errors.append(
                f"{stage}: STATUS.md state '{match.group(1)}' is not one of "
                f"{sorted(VALID_STATES)}")
    return errors


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--stage", choices=STAGES,
                        help="validate a single stage instead of all")
    args = parser.parse_args()

    stages = [args.stage] if args.stage else STAGES
    errors = []
    for stage in stages:
        errors.extend(check_stage(stage))

    if errors:
        for err in errors:
            print(f"FAIL  {err}")
        return 1
    for stage in stages:
        print(f"OK    {stage}")
    print("Structure valid. Machine validation only — "
          "not human release approval.")
    return 0


if __name__ == "__main__":
    sys.exit(main())
