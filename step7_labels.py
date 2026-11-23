"""Step 7: turn Slither findings into labels and count them per split.

Run:  python step7_labels.py
Reads data/splits.csv and data/slither_results.jsonl.
Output: data/labels.csv  one row per contract, one 0/1 column per vulnerability
        class (blank if Slither could not analyse the contract)
        data/label_summary.csv  positives per class and split, for the paper

These are weak labels: Slither has false positives and false negatives.
State this in the paper and check a sample by hand (the ~300-contract check).
"""
import csv
import json
from collections import defaultdict

import config

# Vulnerability classes and the Slither detectors that signal them.
# Benign/event-only reentrancy variants are left out on purpose.
CLASSES = {
    "reentrancy": ["reentrancy-eth", "reentrancy-no-eth"],
    "unchecked_call": ["unchecked-lowlevel", "unchecked-send", "unchecked-transfer"],
    "timestamp": ["timestamp"],
    "tx_origin": ["tx-origin"],
    "delegatecall": ["controlled-delegatecall", "delegatecall-loop"],
    "arbitrary_send": ["arbitrary-send-eth", "arbitrary-send",
                       "arbitrary-send-erc20", "arbitrary-send-erc20-permit"],
    "selfdestruct": ["suicidal"],
    "locked_ether": ["locked-ether"],
    "weak_randomness": ["weak-prng"],
    "uninitialized_storage": ["uninitialized-state", "uninitialized-storage"],
}
DETECTOR_TO_CLASS = {d: c for c, ds in CLASSES.items() for d in ds}
MIN_POSITIVES = 100


def main():
    with (config.DATA / "splits.csv").open() as f:
        # The same address can exist on both chains: key by (chain, address).
        splits = {(r["chain"], r["address"]): r for r in csv.DictReader(f)}
    results = {}
    res_path = config.DATA / "slither_results.jsonl"
    if not res_path.exists():
        raise SystemExit("No Slither results yet: run step6_slither.py first.")
    with res_path.open() as f:
        for line in f:
            try:
                rec = json.loads(line)
            except ValueError:
                continue
            results[(rec["chain"], rec["address"])] = rec   # last record wins

    rows, other_checks = [], defaultdict(int)
    for (chain, addr), s in splits.items():
        rec = results.get((chain, addr))
        row = {"address": addr, "chain": s["chain"], "split": s["split"],
               "test_year": s.get("test_year", ""),
               "status": rec["status"] if rec else "not_run", "solc": rec.get("solc", "") if rec else ""}
        if rec and rec["status"] == "ok":
            found = {DETECTOR_TO_CLASS[f["check"]] for f in rec["findings"]
                     if f["check"] in DETECTOR_TO_CLASS}
            for f in rec["findings"]:
                if f["check"] not in DETECTOR_TO_CLASS:
                    other_checks[f["check"]] += 1
            for c in CLASSES:
                row[c] = int(c in found)
            row["any_vulnerability"] = int(bool(found))
        else:
            for c in list(CLASSES) + ["any_vulnerability"]:
                row[c] = ""
        rows.append(row)

    fields = ["address", "chain", "split", "test_year", "status", "solc"] + list(CLASSES) + ["any_vulnerability"]
    with (config.DATA / "labels.csv").open("w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=fields)
        w.writeheader()
        w.writerows(rows)

    split_names = ["eth_train", "eth_val", "eth_test_time", "bsc_test"]
    status = defaultdict(lambda: defaultdict(int))
    pos = defaultdict(lambda: defaultdict(int))
    for r in rows:
        status[r["split"]][r["status"]] += 1
        if r["status"] == "ok":
            for c in list(CLASSES) + ["any_vulnerability"]:
                pos[c][r["split"]] += r[c]

    print("Analysis status per split:")
    for s in split_names:
        total = sum(status[s].values())
        ok = status[s]["ok"]
        detail = ", ".join(f"{k} {v:,}" for k, v in sorted(status[s].items(), key=lambda kv: -kv[1]) if k != "ok")
        print(f"  {s:14s} {ok:>6,} / {total:>6,} analysed ({100 * ok / max(total, 1):.0f}%)  [{detail}]")

    print("\nContracts flagged per class (Slither):")
    print(f"  {'class':22s}" + "".join(f"{s:>15s}" for s in split_names))
    with (config.DATA / "label_summary.csv").open("w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["class"] + split_names)
        for c in list(CLASSES) + ["any_vulnerability"]:
            vals = [pos[c][s] for s in split_names]
            w.writerow([c] + vals)
            flag = "" if all(status[s]["ok"] == 0 or v >= MIN_POSITIVES for s, v in zip(split_names, vals)) else "  <- few"
            print(f"  {c:22s}" + "".join(f"{v:>15,}" for v in vals) + flag)

    if other_checks:
        top = sorted(other_checks.items(), key=lambda kv: -kv[1])[:8]
        print("\nOther Slither checks seen (not used as labels): "
              + ", ".join(f"{k} ({v:,})" for k, v in top))
    print(f"\nSaved data/labels.csv and data/label_summary.csv. Classes marked '<- few' have "
          f"fewer than {MIN_POSITIVES} positives in some split: use them with care or merge them.")


if __name__ == "__main__":
    main()
