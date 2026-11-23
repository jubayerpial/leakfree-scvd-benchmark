"""Step 9: how accurate are our Slither labels? Compare with expert labels.

Uses the manually annotated dataset of Salzano et al. (EMSE 2026; 2,182
contracts, line-level labels, DASP categories):
  git clone --depth 1 https://github.com/fsalzano/Empirical-Analysis-of-Vulnerability-Detection-Tools-for-Solidity-Smart-Contracts /content/salzano
Run:  python step9_validate_labels.py --repo /content/salzano
      python step9_validate_labels.py --repo /content/salzano --limit 50   # trial

Slither is run on exactly the annotated files (no Etherscan replacement), with
the same compiler choice and settings as step 6. Then each label rule (loose,
main-4, strict) is scored against the experts, at contract level.
Arithmetic (integer overflow) is left out of the ground truth because none of
our label classes covers it.

Output: data/salzano_slither.jsonl     Slither results per contract (resumable)
        data/label_validation.csv      precision / recall / F1 per rule and class
"""
import argparse
import csv
import json
import os
from collections import defaultdict
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

try:
    from tqdm import tqdm
except ImportError:
    def tqdm(x, **_):
        return x

import config
import solcver
import step6_slither as s6
from step7_labels import DETECTOR_TO_CLASS

OUT = config.DATA / "salzano_slither.jsonl"
FOLDERS = {"smartbugs_results": "sb_results_contracts", "smartbugs_curated": "smartbugs_curated",
           "zeus_safe": "zeus_safe_contracts", "zeus_vulnerable": "zeus_vulnerable_contracts"}

# Expert (DASP) category -> our label classes that should catch it.
DASP_TO_OURS = {
    "reentrancy": {"reentrancy"},
    "unchecked_low_calls": {"unchecked_call"},
    "time_manipulation": {"timestamp"},
    "bad_randomness": {"weak_randomness"},
    "access_control": {"tx_origin", "arbitrary_send", "selfdestruct", "delegatecall", "uninitialized_storage"},
    "denial_service": {"locked_ether"},
}
COMPARABLE = set(DASP_TO_OURS)          # DASP categories our classes can detect
MAIN4 = {"reentrancy", "timestamp", "unchecked_call", "arbitrary_send"}
RULES = {
    "loose (any class)": lambda f: f["check"] in DETECTOR_TO_CLASS,
    "main 4 classes": lambda f: DETECTOR_TO_CLASS.get(f["check"]) in MAIN4,
    "High impact, conf Med/High": lambda f: f["check"] in DETECTOR_TO_CLASS
        and f["impact"] == "High" and f["confidence"] in ("Medium", "High"),
    "STRICT (High impact, conf High)": lambda f: f["check"] in DETECTOR_TO_CLASS
        and f["impact"] == "High" and f["confidence"] == "High",
}


def parse_tag(tag):
    """'10: reentrancy; 99: time_manipulation;' -> {'reentrancy', 'time_manipulation'}"""
    cats = set()
    for part in str(tag).split(";"):
        if ":" in part:
            cats.add(part.split(":", 1)[1].strip().lower())
    return cats


def load_dataset(repo):
    rows = []
    files = {}
    for label, folder in FOLDERS.items():
        d = repo / "contracts" / folder
        if d.exists():
            for p in d.iterdir():
                files[(label, p.stem.lower())] = p
    with (repo / "csvs" / "sample_of_interest.csv").open() as f:
        for r in csv.DictReader(f):
            addr = r["contract"].strip().lower()
            p = files.get((r["label"], addr))
            rows.append({"address": addr, "source": r["label"], "path": str(p) if p else "",
                         "expert": sorted(parse_tag(r["tag"]))})
    return rows


def no_etherscan(row, rec, available, tmp):
    # Validation must analyse the annotated file itself, never a downloaded copy.
    rec.update(status="missing_imports", error="validation: Etherscan disabled")
    return False


def run(rows, workers):
    s6.try_etherscan = no_etherscan
    done = set()
    if OUT.exists():
        for line in OUT.open():
            try:
                done.add((json.loads(line)["source"], json.loads(line)["address"]))
            except (ValueError, KeyError):
                pass
    todo = [r for r in rows if r["path"] and (r["source"], r["address"]) not in done]
    print(f"{len(rows)} expert-labelled contracts; {sum(1 for r in rows if not r['path'])} without a file; "
          f"{len(done)} already analysed; running {len(todo)}")
    available = solcver.available_versions()

    def one(r):
        rec = s6.process({"address": r["address"], "chain": "ethereum", "split": "salzano",
                          "path": r["path"]}, available)
        rec.update(source=r["source"], expert=r["expert"])
        return rec

    with OUT.open("a") as out, ThreadPoolExecutor(workers) as pool:
        futs = [pool.submit(one, r) for r in todo]
        for fut in tqdm(as_completed(futs), total=len(futs), unit="contract"):
            try:
                rec = fut.result()
            except Exception as e:
                print(f"\nUnexpected error: {e}")
                continue
            out.write(json.dumps(rec) + "\n")
            out.flush()


def score(tp, fp, fn):
    p = tp / (tp + fp) if tp + fp else float("nan")
    r = tp / (tp + fn) if tp + fn else float("nan")
    f1 = 2 * p * r / (p + r) if p == p and r == r and p + r else float("nan")
    return p, r, f1


def evaluate():
    latest = {}
    for line in OUT.open():
        try:
            rec = json.loads(line)
        except ValueError:
            continue
        latest[(rec["source"], rec["address"])] = rec
    recs = [r for r in latest.values() if r["status"] == "ok"]
    status = defaultdict(int)
    for r in latest.values():
        status[r["status"]] += 1
    print("\nSlither status:", ", ".join(f"{k} {v}" for k, v in sorted(status.items(), key=lambda kv: -kv[1])))
    n_vuln = sum(bool(set(r["expert"]) & COMPARABLE) for r in recs)
    print(f"Analysed {len(recs)} contracts; experts: {n_vuln} vulnerable in comparable categories "
          f"(arithmetic excluded), {len(recs) - n_vuln} not")

    out_rows = []
    print("\nContract level: does the label say 'vulnerable' when experts do?")
    print(f"  {'rule':34s} {'precision':>9} {'recall':>7} {'F1':>6}   TP   FP   FN")
    for name, rule in RULES.items():
        tp = fp = fn = 0
        for r in recs:
            truth = bool(set(r["expert"]) & COMPARABLE)
            pred = any(rule(f) for f in r["findings"])
            tp += truth and pred
            fp += (not truth) and pred
            fn += truth and not pred
        p, rc, f1 = score(tp, fp, fn)
        out_rows.append([name, "any", tp, fp, fn, round(p, 3), round(rc, 3), round(f1, 3)])
        print(f"  {name:34s} {p:9.2f} {rc:7.2f} {f1:6.2f} {tp:5d}{fp:5d}{fn:5d}")

    print("\nPer category (expert category vs our matching classes):")
    for name in ("loose (any class)", "STRICT (High impact, conf High)"):
        rule = RULES[name]
        print(f"  -- {name}")
        for dasp, ours in DASP_TO_OURS.items():
            tp = fp = fn = 0
            for r in recs:
                truth = dasp in r["expert"]
                pred = any(rule(f) and DETECTOR_TO_CLASS.get(f["check"]) in ours for f in r["findings"])
                tp += truth and pred
                fp += (not truth) and pred
                fn += truth and not pred
            if tp + fn == 0 and fp == 0:
                continue
            p, rc, f1 = score(tp, fp, fn)
            out_rows.append([name, dasp, tp, fp, fn, round(p, 3), round(rc, 3), round(f1, 3)])
            print(f"     {dasp:22s} precision {p:5.2f}  recall {rc:5.2f}  (experts: {tp + fn}, flagged: {tp + fp})")

    with (config.DATA / "label_validation.csv").open("w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["rule", "category", "tp", "fp", "fn", "precision", "recall", "f1"])
        w.writerows(out_rows)
    print("\nSaved data/label_validation.csv")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--repo", required=True, type=Path)
    ap.add_argument("--limit", type=int, default=None)
    ap.add_argument("--workers", type=int, default=os.cpu_count() or 2)
    args = ap.parse_args()
    rows = load_dataset(args.repo)
    if args.limit:
        rows = rows[:args.limit]
    run(rows, args.workers)
    evaluate()


if __name__ == "__main__":
    main()
