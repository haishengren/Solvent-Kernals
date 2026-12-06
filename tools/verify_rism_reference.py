#!/usr/bin/env python3
"""Verify the pinned Amber XVV reference data used by the OZ examples."""

from __future__ import annotations

import argparse
import hashlib
from pathlib import Path


EXPECTED_SHA256 = "0c5352b70afe64a1c9c615bfe1651fcd5dbca662ba7030dbea526aa88f32032f"
EXPECTED_HEADER = b"%VERSION  VERSION_STAMP = V0001.001"


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("path", type=Path)
    parser.add_argument("--sha256", default=EXPECTED_SHA256,
                        help="expected SHA256 (default: pinned TIP3P reference)")
    args = parser.parse_args()
    if not args.path.is_file():
        parser.error(f"XVV file does not exist: {args.path}")
    data = args.path.read_bytes()
    if not data.startswith(EXPECTED_HEADER):
        raise SystemExit(f"XVV header is not Amber V0001.001: {args.path}")
    digest = hashlib.sha256(data).hexdigest()
    if digest != args.sha256.lower():
        raise SystemExit(
            f"XVV SHA256 mismatch: expected {args.sha256.lower()}, got {digest}")
    if len(data) < 1024:
        raise SystemExit("XVV reference is unexpectedly small")
    print(f"RISM XVV verified: {args.path} ({len(data)} bytes, SHA256 {digest})")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
