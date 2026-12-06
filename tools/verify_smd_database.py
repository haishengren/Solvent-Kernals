#!/usr/bin/env python3
"""Verify the generated Minnesota SMD descriptor header.

The check is intentionally independent of the C++ compiler. It confirms that
the checked-in header was generated from the supplied text database, that the
declared and parsed row counts agree, and that every source name is preserved
in the generated table.
"""

from __future__ import annotations

import argparse
import hashlib
import re
from pathlib import Path

from generate_smd_database import parse_rows


HASH_RE = re.compile(r"^// Source SHA256: (?P<hash>[0-9a-f]{64})$", re.MULTILINE)
COUNT_RE = re.compile(
    r"std::array<SmdDatabaseRecord,\s*(?P<count>\d+)>\s+kSmdDatabase"
)
METADATA_HASH_RE = re.compile(
    r"kSmdDatabaseSourceSha256\s*=\s*\"(?P<hash>[0-9a-f]{64})\""
)
METADATA_COUNT_RE = re.compile(
    r"kSmdDatabaseRecordCount\s*=\s*(?P<count>\d+)"
)
NAME_RE = re.compile(r'^\s*\{"(?P<name>(?:\\.|[^"\\])*)",', re.MULTILINE)


def cpp_unescape(value: str) -> str:
    return value.replace(r'\"', '"').replace(r'\\', '\\')


def verify(source: Path, header: Path) -> tuple[int, str]:
    rows = parse_rows(source)
    source_hash = hashlib.sha256(source.read_bytes()).hexdigest()
    header_text = header.read_text(encoding="utf-8")

    hash_match = HASH_RE.search(header_text)
    if hash_match is None:
        raise ValueError(f"missing source SHA256 in {header}")
    if hash_match.group("hash") != source_hash:
        raise ValueError(
            f"source SHA256 mismatch: header={hash_match.group('hash')} "
            f"source={source_hash}"
        )
    metadata_hash_match = METADATA_HASH_RE.search(header_text)
    if metadata_hash_match is None or metadata_hash_match.group("hash") != source_hash:
        raise ValueError("public SMD source hash metadata does not match the source")

    count_match = COUNT_RE.search(header_text)
    if count_match is None:
        raise ValueError(f"missing kSmdDatabase array declaration in {header}")
    declared_count = int(count_match.group("count"))
    if declared_count != len(rows):
        raise ValueError(
            f"row count mismatch: header={declared_count} source={len(rows)}"
        )
    metadata_count_match = METADATA_COUNT_RE.search(header_text)
    if metadata_count_match is None or int(metadata_count_match.group("count")) != len(rows):
        raise ValueError("public SMD record-count metadata does not match the source")

    generated_names = [
        cpp_unescape(match.group("name"))
        for match in NAME_RE.finditer(header_text)
    ]
    source_names = [row[0] for row in rows]
    if generated_names != source_names:
        raise ValueError("generated solvent names differ from the source database")

    return len(rows), source_hash


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    repository = Path(__file__).resolve().parents[1]
    parser.add_argument(
        "source",
        nargs="?",
        type=Path,
        default=repository / "下载的参考文献" / "smd" / "mnsddb.txt",
    )
    parser.add_argument(
        "header",
        nargs="?",
        type=Path,
        default=repository / "libsolvent" / "src" / "smd_database.hpp",
    )
    args = parser.parse_args()
    try:
        count, source_hash = verify(args.source, args.header)
    except (OSError, ValueError) as error:
        print(f"ERROR: {error}")
        return 1
    print(f"SMD database verified: {count} rows, source SHA256 {source_hash}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
