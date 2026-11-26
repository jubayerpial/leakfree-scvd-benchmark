"""Re-download the contract source code that the released data refers to.

The release contains addresses, labels and results, but not the contract source
code (the Smart Contract Sanctuary has no licence that allows redistribution).
This script gets the same files back.

Run (Colab or any Linux/macOS machine with git):
    python get_sources.py                      # Sanctuary files + Etherscan files
    python get_sources.py --skip-etherscan     # Sanctuary only (no API key needed)
    python get_sources.py --dest /content      # where to put the Sanctuary clones

Steps
1. Unpacks any compressed data files (*.jsonl.gz, large *.csv.gz).
2. Clones only the needed folders of smart-contract-sanctuary-ethereum and
   -bsc, at the commit recorded in data/SANCTUARY_COMMITS.txt when present.
3. Rewrites the `path` column of the data files to point at your copy.
4. Downloads from Etherscan the contracts made of several files, the hacked
   contracts and the verified 2024-2026 contracts of step 24 (needs ETHERSCAN_API_KEY;
   cached in data/sources/, resumable). Step 26 downloads the remaining Etherscan copies
   it scans with Semgrep by itself.
5. Checks every Sanctuary file against the SHA-256 fingerprint in data/dedup.csv.

Afterwards run:  python step10_build_corpus.py  then  python run_all.py
"""
import argparse
import csv
import gzip
import hashlib
import json
import re
import shutil
import subprocess
from collections import defaultdict
from pathlib import Path

import config
import textnorm

csv.field_size_limit(10**9)
SANCTUARY_RE = re.compile(r"(smart-contract-sanctuary-[a-z]+)/(.*)$")
REPO_URL = "https://github.com/tintinweb/{}"
KEEP_GZ = {"defi_features.csv.gz", "corpus_index.csv.gz"}   # read compressed by the scripts


def unpack():
    for p in sorted(config.DATA.rglob("*.gz")):
        if p.name in KEEP_GZ:
            continue
        out = p.with_suffix("")
        if not out.exists():
            with gzip.open(p, "rb") as fi, out.open("wb") as fo:
                shutil.copyfileobj(fi, fo)
            print(f"  unpacked {p.name}")


def path_files():
    files = []
    for p in sorted(config.DATA.glob("*.csv")):
        with p.open(newline="") as f:
            header = next(csv.reader(f), [])
        if "path" in header:
            files.append(p)
    return files


def needed_folders(files):
    """Sanctuary keeps files in contracts/mainnet/<2 hex>/; return those folders per repo."""
    need = defaultdict(set)
    for p in files:
        with p.open(newline="") as f:
            for r in csv.DictReader(f):
                m = SANCTUARY_RE.search((r.get("path") or "").replace("\\", "/"))
                if m:
                    rel = Path(m.group(2))
                    parts = rel.parts
                    folder = "/".join(parts[:3]) if len(parts) > 3 else str(rel.parent)
                    need[m.group(1)].add(folder)
    return need


def commits():
    out = {}
    f = config.DATA / "SANCTUARY_COMMITS.txt"
    if f.exists():
        for line in f.read_text().split("\n"):
            if line.strip():
                name, sha = line.split()
                out[name] = sha
    return out


def git(*args, cwd=None):
    subprocess.run(["git", *args], cwd=cwd, check=True)


def clone(dest, need):
    pinned = commits()
    for name, folders in need.items():
        repo = dest / name
        if not (repo / ".git").exists():
            git("clone", "--depth", "1", "--filter=blob:none", "--no-checkout", REPO_URL.format(name), str(repo))
        sha = pinned.get(name)
        if sha:
            try:
                git("fetch", "--depth", "1", "--filter=blob:none", "origin", sha, cwd=repo)
                ref = sha
            except subprocess.CalledProcessError:
                print(f"  commit {sha[:10]} not available; using the latest version of {name}")
                ref = "HEAD"
        else:
            ref = "HEAD"
        git("sparse-checkout", "set", *sorted(folders), cwd=repo)
        git("checkout", "--quiet", ref, cwd=repo)
        print(f"  {name}: {len(folders)} folders checked out at {ref[:10]}")


def rewrite_paths(files, dest):
    for p in files:
        with p.open(newline="") as f:
            reader = csv.DictReader(f)
            fields = reader.fieldnames
            rows = list(reader)
        for r in rows:
            m = SANCTUARY_RE.search((r.get("path") or "").replace("\\", "/"))
            if m:
                r["path"] = str(dest / m.group(1) / m.group(2))
        with p.open("w", newline="") as f:
            w = csv.DictWriter(f, fieldnames=fields)
            w.writeheader()
            w.writerows(rows)
        print(f"  {p.name}: paths now point to {dest}")


def etherscan_downloads():
    import step6_slither as s6
    todo = []
    for name in ("slither_results.jsonl", "exploit_slither.jsonl"):
        p = config.DATA / name
        if not p.exists():
            continue
        for line in p.open():
            r = json.loads(line)
            if r.get("source") == "etherscan" or name.startswith("exploit"):
                todo.append((r["chain"], r["address"]))
    for chain in config.CHAIN_IDS:                    # verified 2024-2026 contracts (step 24)
        p = config.DATA / "recent" / f"{chain}_index.csv"
        if p.exists():
            for r in csv.DictReader(p.open(newline="")):
                if r.get("verified") == "1":
                    todo.append((chain, r["address"].lower()))
    todo = sorted(set(todo))
    missing = [t for t in todo if not (config.DATA / "sources" / t[0] / f"{t[1]}.json").exists()]
    print(f"  {len(todo):,} contracts come from Etherscan; {len(missing):,} still to download")
    failed = 0
    for i, (chain, addr) in enumerate(missing, 1):
        try:
            if s6.fetch_sources(chain, addr) is None:
                failed += 1
        except Exception as e:                       # keep going; re-run to retry
            failed += 1
            print(f"  {chain} {addr}: {e}")
        if i % 200 == 0:
            print(f"  {i:,}/{len(missing):,}")
    print(f"  done; {failed} could not be downloaded (re-run to retry)")


def verify():
    p = config.DATA / "dedup.csv"
    if not p.exists():
        return
    ok = bad = missing = 0
    with p.open(newline="") as f:
        for r in csv.DictReader(f):
            path = Path(r.get("path") or "")
            if not path.exists():
                missing += 1
                continue
            h = hashlib.sha256(textnorm.normalise(textnorm.read_source(path)).encode()).hexdigest()
            if h == r["sha256"]:
                ok += 1
            else:
                bad += 1
    print(f"  identical: {ok:,}   changed since our download: {bad:,}   not found: {missing:,}")
    if bad or missing:
        print("  A few changed or missing files are expected if the Sanctuary was updated;"
              " results may then differ slightly.")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dest", default=str(config.ROOT), help="folder for the Sanctuary clones")
    ap.add_argument("--skip-etherscan", action="store_true")
    args = ap.parse_args()
    dest = Path(args.dest).resolve()

    print("1. Unpacking data files")
    unpack()
    files = path_files()
    need = needed_folders(files)
    print("\n2. Cloning the needed Sanctuary folders")
    clone(dest, need)
    print("\n3. Pointing the data files at your copy")
    rewrite_paths(files, dest)
    if not args.skip_etherscan:
        print("\n4. Etherscan downloads (multi-file, hacked and 2024-2026 contracts)")
        if not config.ETHERSCAN_API_KEY:
            print("  ETHERSCAN_API_KEY is not set: skipped. Set it and run again.")
        else:
            etherscan_downloads()
    print("\n5. Checking the Sanctuary files against the published fingerprints")
    verify()
    print("\nNext: python step10_build_corpus.py   then   python run_all.py")


if __name__ == "__main__":
    main()
