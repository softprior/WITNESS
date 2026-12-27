"""Build text suites from verified local public assets."""

from __future__ import annotations
import argparse
from pathlib import Path
from data_tools.text_suite import build_and_save_text_suite, build_external_evals


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("suite", choices=("paired", "external"))
    parser.add_argument("--raw-dir", type=Path, required=True)
    parser.add_argument("--destination", type=Path, required=True)
    args = parser.parse_args(argv)
    if args.suite == "paired":
        build_and_save_text_suite(args.raw_dir, args.destination)
    else:
        build_external_evals(args.raw_dir, args.destination)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
