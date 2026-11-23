"""Step 10: gather code and labels of every contract into one file.

Run:  python step10_build_corpus.py
Needs: data/splits.csv, data/slither_results.jsonl, data/exploit_slither.jsonl,
       data/sources/ (Etherscan copies) and, for single-file contracts, the
       Sanctuary folders under /content (re-clone them if Colab restarted).
Output: data/corpus.jsonl.gz, one line per contract:
  chain, address, split (eth_train / eth_val / eth_test_time / bsc_test / exploit),
  year, random_split, code (comments removed, normalised tokens),
  labels: main4, timestamp, loose, strict (Slither) and hacked (1 = real exploit)
Contracts Slither could not analyse have no Slither labels and are skipped
(they are listed in the summary). Later models read only this file.
"""
import csv
import gzip
import json
from collections import Counter
from pathlib import Path

import config
import textnorm
from step7_labels import DETECTOR_TO_CLASS

MAIN4 = {"reentrancy", "timestamp", "unchecked_call", "arbitrary_send"}
MAX_CHARS = 400_000          # very large files are cut (they are rare)


def labels(findings):
    cls = lambda f: DETECTOR_TO_CLASS.get(f["check"])
    return {
        "main4": int(any(cls(f) in MAIN4 for f in findings)),
        "timestamp": int(any(cls(f) == "timestamp" for f in findings)),
        "loose": int(any(cls(f) is not None for f in findings)),
        "strict": int(any(cls(f) is not None and f["impact"] == "High" and f["confidence"] == "High"
                          for f in findings)),
    }


def latest(path):
    out = {}
    if path.exists():
        for line in path.open():
            try:
                r = json.loads(line)
            except ValueError:
                continue
            out[(r["chain"], r["address"])] = r
    return out


def source_text(chain, address, path):
    """Prefer the complete Etherscan copy (all files); else the Sanctuary file."""
    cached = config.DATA / "sources" / chain / f"{address}.json"
    if cached.exists():
        try:
            files = json.loads(cached.read_text())["files"]
            return "\n".join(files[k] for k in sorted(files)), "etherscan"
        except (ValueError, KeyError):
            pass
    if path and Path(path).exists():
        return textnorm.read_source(path), "sanctuary"
    return None, "missing"


def main():
    slither = latest(config.DATA / "slither_results.jsonl")
    exploits = latest(config.DATA / "exploit_slither.jsonl")
    random_split = {}
    with (config.DATA / "random_split.csv").open() as f:
        for r in csv.DictReader(f):
            random_split[(r["chain"], r["address"])] = r["split"]

    items = []
    with (config.DATA / "splits.csv").open() as f:
        for r in csv.DictReader(f):
            items.append((r["chain"], r["address"], r["split"], r["date"], r["path"], 0))
    for (chain, addr), r in exploits.items():
        items.append((chain, addr, "exploit", r.get("date", ""), "", 1))

    out_path = config.DATA / "corpus.jsonl.gz"
    stats = Counter()
    with gzip.open(out_path, "wt") as out:
        for chain, addr, split, date, path, hacked in items:
            rec = (exploits if hacked else slither).get((chain, addr))
            if not rec or rec["status"] != "ok":
                stats[(split, "no_slither_result")] += 1
                continue
            text, origin = source_text(chain, addr, path)
            if text is None:
                stats[(split, "source_missing")] += 1
                continue
            code = textnorm.normalise(text)[:MAX_CHARS]
            row = {"chain": chain, "address": addr, "split": split, "year": date[:4],
                   "random_split": random_split.get((chain, addr), ""), "origin": origin,
                   "hacked": hacked, **labels(rec["findings"]), "code": code}
            out.write(json.dumps(row) + "\n")
            stats[(split, "saved")] += 1

    print(f"Saved {out_path}")
    for split in ["eth_train", "eth_val", "eth_test_time", "bsc_test", "exploit"]:
        parts = {k[1]: v for k, v in stats.items() if k[0] == split}
        print(f"  {split:14s} saved {parts.get('saved', 0):>6,}   "
              + ", ".join(f"{k} {v:,}" for k, v in parts.items() if k != "saved"))
    missing = sum(v for k, v in stats.items() if k[1] == "source_missing")
    if missing:
        print(f"\n{missing:,} contracts had no source file: re-clone the Sanctuary folders "
              "(setup cell) and run this step again.")


if __name__ == "__main__":
    main()
