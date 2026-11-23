"""Step 2: get the deployment date of every sampled contract.

Run:  python step2_fetch_dates.py --chain ethereum
      python step2_fetch_dates.py --chain bsc
Ethereum: Etherscan, 1 call per 5 contracts (30,000 contracts: about 40 minutes).
BSC: NodeReal, 1 call per contract (30,000 contracts: about 100 minutes).
Safe to stop and re-run: it skips contracts it already has.
Output: data/<chain>_dates.csv
"""
import argparse
import csv
from datetime import datetime, timezone

try:
    from tqdm import tqdm
except ImportError:          # progress bar is optional
    def tqdm(x, **_):
        return x

import config
from etherscan import Etherscan, EtherscanError
from nodereal import NodeReal, NodeRealError

FIELDS = ["address", "chain", "creator", "tx_hash", "block", "timestamp", "date"]


def load_done(path):
    if not path.exists():
        return set()
    with path.open() as f:
        return {r["address"] for r in csv.DictReader(f)}


def batches(chain, todo):
    """Yield lists of creation records. Ethereum asks 5 at a time; BSC one at a time."""
    if chain == "bsc":
        api = NodeReal()
        for a in tqdm(todo, unit="contract"):
            try:
                rec = api.contract_creation(a)
            except NodeRealError as e:
                yield [a], None, str(e)
                continue
            yield [a], [rec] if rec else [], None
    else:
        api = Etherscan()
        for i in tqdm(range(0, len(todo), 5), unit="batch"):
            batch = todo[i:i + 5]
            try:
                yield batch, api.contract_creation(chain, batch), None
            except EtherscanError as e:
                yield batch, None, str(e)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--chain", required=True, choices=list(config.CHAIN_IDS))
    args = ap.parse_args()

    sample_path = config.DATA / f"{args.chain}_sample.csv"
    out_path = config.DATA / f"{args.chain}_dates.csv"
    with sample_path.open() as f:
        addresses = [r["address"] for r in csv.DictReader(f)]
    done = load_done(out_path)
    todo = [a for a in addresses if a not in done]
    print(f"{len(done):,} already done, {len(todo):,} to fetch")

    new_file = not out_path.exists()
    failed, missing = [], 0
    with out_path.open("a", newline="") as f:
        w = csv.DictWriter(f, fieldnames=FIELDS)
        if new_file:
            w.writeheader()
        for batch, results, err in batches(args.chain, todo):
            if err:
                print(f"\nFailed ({err}); will retry on the next run: {batch}")
                failed.extend(batch)
                continue
            missing += len(batch) - len(results)
            for r in results:
                ts = int(r["timestamp"])
                w.writerow({
                    "address": r["contractAddress"].lower(),
                    "chain": args.chain,
                    "creator": r.get("contractCreator", ""),
                    "tx_hash": r.get("txHash", ""),
                    "block": r.get("blockNumber", ""),
                    "timestamp": ts,
                    "date": datetime.fromtimestamp(ts, tz=timezone.utc).date().isoformat(),
                })
            f.flush()
    if failed:
        print(f"{len(failed)} contracts failed. Re-run this step to retry them.")
    if missing:
        print(f"{missing} contracts had no creation record and are left out.")
    print(f"Done. Dates saved to {out_path}")


if __name__ == "__main__":
    main()
