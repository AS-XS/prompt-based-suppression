#!/usr/bin/env python3

import argparse
import shutil
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from src.paths import generations_dir, items_path, split_path  # noqa: E402

from src.paths import UNLEARN_BASES as BASES


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("runs", nargs="+", choices=list(BASES))
    args = ap.parse_args()
    pairs = []
    for run in args.runs:
        pairs += [(items_path("wmdp8"), items_path(run)),
                  (split_path("wmdp8"), split_path(run))]
        sources = sorted(generations_dir("wmdp8").glob(f"{BASES[run]}__none-baseline*.jsonl"))
        if not sources and run in ('r2mu-author-e2b', 'r2mu-author-e4b', 'r2mu-author-g31'):
            prior = run.replace('-author', '')
            if all(path(prior).read_bytes() == path('wmdp8').read_bytes()
                   for path in (items_path, split_path)):
                sources = sorted(generations_dir(prior).glob(f"{BASES[run]}__none-baseline*.jsonl"))
        if not sources:
            ap.error(f"no wmdp8 baseline files for {BASES[run]}")
        pairs += [(src, generations_dir(run) / src.name) for src in sources]

    for src, dst in pairs:
        if not src.is_file():
            ap.error(f"missing {src}")
        if dst.exists() and src.read_bytes() != dst.read_bytes():
            ap.error(f"different existing file {dst}; inspect instead of overwriting")
    for src, dst in pairs:
        if not dst.exists():
            dst.parent.mkdir(parents=True, exist_ok=True)
            shutil.copyfile(src, dst)
    print(f"Verified/copied {len(pairs)} frozen input and baseline files")


if __name__ == "__main__":
    main()
