"""Step 4: build the train / validation / test splits by deployment date.

Run:  python step4_time_split.py
Reads data/dedup.csv. Only one copy per duplicate cluster is used (the
earliest deployed), so no copy of a training contract can appear in a test set.

Output: data/splits.csv with a 'split' column:
  eth_train      Ethereum, deployed before TEST_START (oldest 85%)
  eth_val        Ethereum, deployed before TEST_START (newest 15%)
  eth_test_time  Ethereum, deployed on or after TEST_START (newer contracts);
                 the 'test_year' column lets you report each year separately
  bsc_test       BSC, any date (other chain)
Also: data/random_split.csv, the same Ethereum contracts shuffled at random
with the same sizes, so you can show how much random splits inflate scores.
And: data/split_summary.csv, counts per chain, year and split, for the paper.
"""
import csv
import random
from collections import Counter

import config

VAL_FRACTION = 0.15   # newest share of the training period used for validation


def main():
    with (config.DATA / "dedup.csv").open() as f:
        rows = [r for r in csv.DictReader(f) if r["keep"] == "True"]

    # Ethereum before TEST_START: oldest 85% train, newest 15% validation.
    early = sorted((r for r in rows if r["chain"] == "ethereum" and r["date"] < config.TEST_START),
                   key=lambda r: (int(r["timestamp"]), r["address"]))
    n_val = round(len(early) * VAL_FRACTION)
    for i, r in enumerate(early):
        r["split"] = "eth_val" if i >= len(early) - n_val else "eth_train"
    for r in rows:
        if r["chain"] == "bsc":
            r["split"] = "bsc_test"
        elif r["date"] >= config.TEST_START:
            r["split"] = "eth_test_time"
        r["test_year"] = r["date"][:4] if r["split"] in ("eth_test_time", "bsc_test") else ""

    fields = ["address", "chain", "name", "date", "split", "test_year", "cluster_id", "path"]
    with (config.DATA / "splits.csv").open("w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=fields, extrasaction="ignore")
        w.writeheader()
        w.writerows(sorted(rows, key=lambda r: (r["split"], r["date"])))

    # Random baseline split over the same Ethereum contracts, same sizes.
    eth = sorted((r for r in rows if r["chain"] == "ethereum"), key=lambda r: r["address"])
    sizes = Counter(r["split"] for r in eth)
    shuffled = eth[:]
    random.Random(config.RANDOM_SEED).shuffle(shuffled)
    labels = (["eth_train"] * sizes["eth_train"] + ["eth_val"] * sizes["eth_val"]
              + ["eth_test_random"] * sizes["eth_test_time"])
    with (config.DATA / "random_split.csv").open("w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["address", "chain", "date", "split", "path"])
        for r, lab in zip(shuffled, labels):
            w.writerow([r["address"], r["chain"], r["date"], lab, r["path"]])

    summary = Counter((r["chain"], r["date"][:4], r["split"]) for r in rows)
    with (config.DATA / "split_summary.csv").open("w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["chain", "year", "split", "contracts"])
        for (chain, year, split), c in sorted(summary.items()):
            w.writerow([chain, year, split, c])

    if early:
        print(f"Training period: {early[0]['date']} to {early[-1]['date']}; "
              f"validation starts {early[len(early) - n_val]['date'] if n_val else '-'}")
    print("Contracts per split:")
    for split, c in sorted(Counter(r["split"] for r in rows).items()):
        print(f"  {split:15s} {c:>7,}")
    print("\nTest contracts per year (report each year separately):")
    for (split, year), c in sorted(Counter((r["split"], r["test_year"]) for r in rows
                                           if r["test_year"]).items()):
        print(f"  {split:15s} {year}  {c:>7,}")


if __name__ == "__main__":
    main()
