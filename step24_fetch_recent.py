"""
Step 24 - Ordinary contracts deployed in 2024-2026 (answers the "temporal mismatch" concern)

Our ordinary contracts come from the Smart Contract Sanctuary and stop in mid-2023, but the test
exploits run to 2026. This step collects a fresh random sample of VERIFIED contracts deployed
from 2024-01-01 to today, so the 2025-26 exploits can be compared with contracts of the same era.

How the sample is drawn (no list of contracts is needed):
  1. Find the first and last block of the period (binary search on block timestamps).
  2. Pick blocks uniformly at random in that range (so deployment dates are spread evenly in time).
  3. In each block, every transaction with no recipient creates a contract; its address is
     computed from the sender and nonce (keccak.py), so no extra call is needed.
  4. Ask Etherscan for the verified source of each new contract; unverified ones are recorded and
     skipped. Contracts made by other contracts (factories) are not seen by this method; this is
     stated in the paper.

Everything is saved as it goes, so you can stop at any time and run the same command again to
continue (Colab disconnects after a while; that is fine).

Run (Colab):
    import os; os.environ["ETHERSCAN_API_KEY"] = "..."      # never paste the key into the chat
    !python step24_fetch_recent.py --target 1500             # Ethereum, about 3-6 hours in total
    !python step24_fetch_recent.py --chain bsc --target 1500 # optional; also needs NODEREAL_API_KEY
Options: --start 2024-01-01  --end YYYY-MM-DD (default today)  --hours 1.5 (stop after this long)
         --year 2024 (top up one year: BSC's block time fell in 2025, so uniform block sampling
         gives 2024 few contracts; this samples 2024 blocks only, in their own random order)

Writes: data/recent/<chain>_index.csv   one row per contract found (verified or not)
        data/recent/<chain>_blocks.txt  blocks already processed
        data/sources/<chain>/<address>.json  verified sources (same cache as step 6)
"""
import argparse
import csv
import time
from datetime import datetime, timezone

import numpy as np
import requests

import config
from keccak import created_address

FIELDS = ["address", "block", "timestamp", "date", "creator", "verified", "name", "compiler"]


class Chain:
    """Block access: Ethereum through Etherscan's proxy API, BSC through NodeReal."""

    def __init__(self, chain):
        self.chain = chain
        if chain == "bsc":
            from nodereal import NodeReal
            self.nr = NodeReal()
        else:
            from etherscan import Etherscan
            self.es = Etherscan()

    def rpc(self, method, params, retries=6):
        if self.chain == "bsc":
            return self.nr._call(method, params)
        q = {"module": "proxy", "action": method}
        if method == "eth_getBlockByNumber":
            q.update(tag=params[0], boolean="true" if params[1] else "false")
        last = ""
        for attempt in range(retries):
            self.es._wait_turn()
            try:
                r = self.es.session.get(config.ETHERSCAN_URL, timeout=30, params=dict(
                    q, chainid=config.CHAIN_IDS[self.chain], apikey=self.es.api_key))
                r.raise_for_status()
                data = r.json()
            except (requests.RequestException, ValueError) as e:
                last = str(e)
                time.sleep(2 ** attempt)
                continue
            res = data.get("result")
            if data.get("error"):
                last = str(data["error"])
            elif isinstance(res, str) and not res.startswith("0x"):
                last = res                                   # e.g. "Max rate limit reached"
            else:
                return res
            time.sleep(2 ** attempt)
        raise RuntimeError(f"{method} failed: {last}")

    def latest_block(self):
        return int(self.rpc("eth_blockNumber", []), 16)

    def block(self, n, full=True):
        return self.rpc("eth_getBlockByNumber", [hex(n), full])

    def block_time(self, n):
        return int(self.block(n, full=False)["timestamp"], 16)

    def first_block_after(self, ts, lo, hi):
        """Smallest block number in [lo, hi] whose timestamp is >= ts."""
        while lo < hi:
            mid = (lo + hi) // 2
            if self.block_time(mid) < ts:
                lo = mid + 1
            else:
                hi = mid
        return lo


def day_ts(s):
    return int(datetime.strptime(s, "%Y-%m-%d").replace(tzinfo=timezone.utc).timestamp())


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--chain", default="ethereum", choices=list(config.CHAIN_IDS))
    ap.add_argument("--start", default="2024-01-01")
    ap.add_argument("--end", default=datetime.now(timezone.utc).strftime("%Y-%m-%d"))
    ap.add_argument("--target", type=int, default=1500, help="stop after this many verified contracts")
    ap.add_argument("--hours", type=float, default=0, help="stop after this many hours (0 = no limit)")
    ap.add_argument("--year", default="", help="top up one year only (e.g. 2024): sample blocks of that year "
                                               "and count only that year's verified contracts towards --target")
    args = ap.parse_args()
    if args.year:
        args.start, args.end = f"{args.year}-01-01", f"{args.year}-12-31"

    import step6_slither as s6                               # reuse the cached source download
    out = config.DATA / "recent"
    out.mkdir(parents=True, exist_ok=True)
    index_path = out / f"{args.chain}_index.csv"
    blocks_path = out / f"{args.chain}_blocks.txt"
    range_path = out / (f"{args.chain}_range_{args.year}.txt" if args.year else f"{args.chain}_range.txt")

    ch = Chain(args.chain)
    if range_path.exists():
        lo, hi = map(int, range_path.read_text().split())
    else:
        print("Finding the block range (about 60 quick calls)...")
        top = ch.latest_block()
        lo = ch.first_block_after(day_ts(args.start), 1, top)
        hi = ch.first_block_after(day_ts(args.end) + 86400, lo, top) - 1
        range_path.write_text(f"{lo} {hi}")
    print(f"{args.chain}: blocks {lo:,} to {hi:,} ({args.start} to {args.end})")

    done = set()
    if blocks_path.exists():
        done = {int(x) for x in blocks_path.read_text().split()}
    rows = []
    if index_path.exists():
        rows = list(csv.DictReader(index_path.open()))
    seen = {r["address"] for r in rows}
    n_ver = sum(r["verified"] == "1" and (not args.year or r["date"][:4] == args.year) for r in rows)
    print(f"Already done: {len(done):,} blocks, {len(rows):,} new contracts, {n_ver:,} verified"
          + (f" in {args.year}" if args.year else ""))
    if n_ver >= args.target:
        print("Target already reached. Nothing to do.")
        return

    # the same random order of blocks every time, so a restart continues the same sample
    rng = np.random.default_rng(config.RANDOM_SEED + (int(args.year) if args.year else 0))
    span = hi - lo + 1
    order = lo + rng.permutation(span) if span <= 50_000_000 else lo + rng.integers(0, span, 5_000_000)
    new_index = not index_path.exists()
    fi = index_path.open("a", newline="")
    w = csv.DictWriter(fi, fieldnames=FIELDS)
    if new_index:
        w.writeheader()
    fb = blocks_path.open("a")
    t0, n_blocks, last_print = time.time(), 0, time.time()
    try:
        for b in order:
            b = int(b)
            if b in done:
                continue
            if args.hours and time.time() - t0 > args.hours * 3600:
                print(f"Time limit of {args.hours} h reached; run again to continue.")
                break
            blk = ch.block(b)
            ts = int(blk["timestamp"], 16)
            date = datetime.fromtimestamp(ts, timezone.utc).strftime("%Y-%m-%d")
            for tx in blk.get("transactions", []):
                if tx.get("to") or len(tx.get("input", "")) < 200:   # not a contract creation
                    continue
                addr = created_address(tx["from"], int(tx["nonce"], 16))
                if addr in seen:
                    continue
                seen.add(addr)
                try:
                    rec = s6.fetch_sources(args.chain, addr)
                except Exception as e:                                # keep going; logged as unverified
                    print(f"  source of {addr}: {e}")
                    rec = None
                ok = bool(rec and rec.get("files"))
                n_ver += ok
                w.writerow({"address": addr, "block": b, "timestamp": ts, "date": date,
                            "creator": tx["from"].lower(), "verified": int(ok),
                            "name": rec.get("name", "") if ok else "", "compiler": rec.get("compiler", "") if ok else ""})
            fb.write(f"{b}\n")
            done.add(b)
            n_blocks += 1
            if n_blocks % 25 == 0:
                fi.flush()
                fb.flush()
            if time.time() - last_print > 60:
                hrs = (time.time() - t0) / 3600
                print(f"  {len(done):,} blocks | {len(seen):,} new contracts | {n_ver:,} verified "
                      f"| {n_blocks / max(hrs, 1e-9):,.0f} blocks/hour")
                last_print = time.time()
            if n_ver >= args.target:
                print(f"Target of {args.target:,} verified contracts reached" + (f" for {args.year}." if args.year else "."))
                break
    finally:
        fi.close()
        fb.close()
    rows = list(csv.DictReader(index_path.open()))
    years = {}
    for r in rows:
        if r["verified"] == "1":
            years[r["date"][:4]] = years.get(r["date"][:4], 0) + 1
    print(f"Done for now: {len(done):,} blocks, {len(rows):,} new contracts, "
          f"{sum(r['verified'] == '1' for r in rows):,} verified; verified per year: {sorted(years.items())}")


if __name__ == "__main__":
    main()
