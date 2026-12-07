#!/usr/bin/env python3
"""
FieldHunter literal evaluation CLI (original FieldHunter paper Section 3.2 heuristics).

Only implements FH's binary message handling using n-grams (not textual using delimiters).
"""
from __future__ import annotations

import argparse
from typing import Optional, Sequence

from fieldhunter.cli import build_fieldhunter_parser, run_fieldhunter_cli


def build_parser() -> argparse.ArgumentParser:
    return build_fieldhunter_parser("Re-implementation of FieldHunter (original paper heuristics).")


def main(argv: Optional[Sequence[str]] = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    return run_fieldhunter_cli(args, relaxed=False, inference_title="fieldhunter-literal")


if __name__ == "__main__":
    raise SystemExit(main())
