"""Step 1: list verified contracts from a local copy of Smart Contract Sanctuary
and draw a random sample per chain.

Run:  python step1_list_contracts.py --chain ethereum --sanctuary path/to/smart-contract-sanctuary-ethereum
      python step1_list_contracts.py --chain bsc      --sanctuary path/to/smart-contract-sanctuary-bsc
Output: data/<chain>_sample.csv  (address, chain, name, path)
"""
import argparse
import csv
import random
import re
from pathlib import Path

import config

# Sanctuary file names start with the address, with or without "0x":
#   70edb3c3aaac0c8148269f49e7911d9069ae5295_ERC20.sol
ADDR_RE = re.compile(r"^(?:0x)?([0-9a-fA-F]{40})(?![0-9a-fA-F])")


def find_contracts(root: Path):
    """Yield (address, name, path) for every .sol file whose name or folder
    contains an address. Handles the sanctuary's '<address>_<Name>.sol' files
    and multi-file contracts stored in a folder named after the address."""
    seen = set()
    for p in root.rglob("*.sol"):
        if any(part in {".git", "node_modules"} for part in p.parts):
            continue
        rel = p.relative_to(root)
        m = None
        for part in reversed(rel.parts):   # prefer the innermost match
            m = ADDR_RE.search(part)
            if m:
                break
        if not m:
            continue
        addr = "0x" + m.group(1).lower()
        if addr in seen:
            continue                       # multi-file contract: keep first file as pointer
        seen.add(addr)
        stem = p.stem
        name = stem.split("_", 1)[1] if "_" in stem and ADDR_RE.match(stem) else stem
        # For folders, point at the folder so all files are read later.
        target = p if ADDR_RE.search(p.name) else p.parent
        yield addr, name, target


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--chain", required=True, choices=list(config.CHAIN_IDS))
    ap.add_argument("--sanctuary", required=True, type=Path)
    ap.add_argument("--n", type=int, default=None, help="sample size (default from config)")
    args = ap.parse_args()

    rows = sorted(find_contracts(args.sanctuary))   # fixed order -> same sample every run
    print(f"Found {len(rows):,} contracts in {args.sanctuary}")
    n = args.n or config.SAMPLE_SIZE[args.chain]
    rng = random.Random(config.RANDOM_SEED)
    sample = rows if len(rows) <= n else rng.sample(rows, n)
    sample.sort()

    out = config.DATA / f"{args.chain}_sample.csv"
    with out.open("w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["address", "chain", "name", "path"])
        for addr, name, path in sample:
            w.writerow([addr, args.chain, name, str(path.resolve())])
    print(f"Saved {len(sample):,} contracts to {out}")


if __name__ == "__main__":
    main()
