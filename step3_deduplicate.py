"""Step 3: remove exact and near-duplicate contracts, within and across chains.

Run:  python step3_deduplicate.py
Reads data/<chain>_sample.csv and data/<chain>_dates.csv for both chains.
Output: data/dedup.csv with one row per contract:
  cluster_id      contracts that are copies of each other share an id
  keep            True for the one copy kept per cluster (the earliest deployed)
  cross_chain     True if the cluster has copies on both Ethereum and BSC
  dup_type        exact / near / unique

How it works
1. Normalise each contract: drop comments, pragma and licence lines, and whitespace.
2. Exact copies: identical normalised text (SHA-256).
3. Near copies: string and number literals are replaced by placeholders, then
   MinHash over 5-token windows with LSH banding; two contracts
   whose estimated Jaccard similarity is >= NEAR_DUP_THRESHOLD join a cluster.
   Within each LSH bucket every member is compared with the bucket's first
   member, which keeps the cost linear for large clone families.
"""
import csv
import hashlib
from collections import defaultdict

import numpy as np

try:
    from tqdm import tqdm
except ImportError:
    def tqdm(x, **_):
        return x

import config
import textnorm as tn

BANDS = 16   # 16 bands x 8 rows = 128 permutations; candidate threshold ~0.71


class UnionFind:
    def __init__(self, n):
        self.p = list(range(n))

    def find(self, x):
        while self.p[x] != x:
            self.p[x] = self.p[self.p[x]]
            x = self.p[x]
        return x

    def union(self, a, b):
        ra, rb = self.find(a), self.find(b)
        if ra != rb:
            self.p[max(ra, rb)] = min(ra, rb)


def load_contracts():
    rows = []
    for chain in config.CHAIN_IDS:
        sp = config.DATA / f"{chain}_sample.csv"
        dp = config.DATA / f"{chain}_dates.csv"
        if not sp.exists():
            print(f"Skipping {chain}: {sp.name} not found")
            continue
        dates = {}
        if dp.exists():
            with dp.open() as f:
                dates = {r["address"]: r for r in csv.DictReader(f)}
        with sp.open() as f:
            for r in csv.DictReader(f):
                d = dates.get(r["address"])
                if d is None:
                    continue   # no deployment date -> cannot be used in a time split
                rows.append({**r, "timestamp": int(d["timestamp"]), "date": d["date"]})
    return rows


def main():
    rows = load_contracts()
    n = len(rows)
    print(f"Loaded {n:,} contracts with deployment dates")
    if n == 0:
        return

    perms = tn.make_perms(config.MINHASH_PERMUTATIONS, config.RANDOM_SEED)
    rows_per_band = config.MINHASH_PERMUTATIONS // BANDS
    uf = UnionFind(n)
    exact = {}
    sigs = np.zeros((n, config.MINHASH_PERMUTATIONS), dtype=np.uint64)
    near_kind = [None] * n

    for i, r in enumerate(tqdm(rows, unit="contract")):
        norm = tn.normalise(tn.read_source(r["path"]))
        r["n_tokens"] = norm.count(" ") + 1 if norm else 0
        h = hashlib.sha256(norm.encode()).hexdigest()
        r["sha256"] = h
        if h in exact:
            uf.union(i, exact[h])
            near_kind[i] = "exact"
            near_kind[exact[h]] = near_kind[exact[h]] or "exact"
            sigs[i] = sigs[exact[h]]
            continue
        exact[h] = i
        toks = tn.abstract_tokens(tn.tokens(norm))
        sigs[i] = tn.minhash(tn.shingle_hashes(toks, config.SHINGLE_SIZE), perms)

    # LSH: contracts that share any band go into the same bucket.
    reps = sorted(set(exact.values()))
    for b in range(BANDS):
        buckets = defaultdict(list)
        cols = slice(b * rows_per_band, (b + 1) * rows_per_band)
        for i in reps:
            buckets[sigs[i, cols].tobytes()].append(i)
        for members in buckets.values():
            if len(members) < 2:
                continue
            first = members[0]
            for j in members[1:]:
                if uf.find(j) == uf.find(first):
                    continue
                if tn.jaccard_estimate(sigs[first], sigs[j]) >= config.NEAR_DUP_THRESHOLD:
                    uf.union(first, j)
                    near_kind[first] = near_kind[first] or "near"
                    near_kind[j] = near_kind[j] or "near"

    clusters = defaultdict(list)
    for i in range(n):
        clusters[uf.find(i)].append(i)

    out_rows = []
    stats = defaultdict(int)
    for cid, (root, members) in enumerate(sorted(clusters.items())):
        members.sort(key=lambda i: (rows[i]["timestamp"], rows[i]["chain"], rows[i]["address"]))
        chains = {rows[i]["chain"] for i in members}
        for rank, i in enumerate(members):
            r = rows[i]
            kind = "unique" if len(members) == 1 else (near_kind[i] or "near")
            out_rows.append({
                "address": r["address"], "chain": r["chain"], "name": r["name"],
                "date": r["date"], "timestamp": r["timestamp"], "n_tokens": r["n_tokens"],
                "sha256": r["sha256"], "cluster_id": cid, "cluster_size": len(members),
                "keep": rank == 0, "cross_chain": len(chains) > 1, "dup_type": kind,
                "path": r["path"],
            })
            stats[(r["chain"], "total")] += 1
            if rank == 0:
                stats[(r["chain"], "kept")] += 1
            if rank > 0 and r["chain"] != rows[members[0]]["chain"]:
                stats[(r["chain"], "dropped_cross_chain")] += 1

    out = config.DATA / "dedup.csv"
    with out.open("w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(out_rows[0]))
        w.writeheader()
        w.writerows(out_rows)

    print(f"\nSaved {out}")
    for chain in config.CHAIN_IDS:
        t, k = stats[(chain, "total")], stats[(chain, "kept")]
        if t:
            print(f"  {chain}: {t:,} contracts -> {k:,} kept "
                  f"({100 * (t - k) / t:.1f}% were duplicates; "
                  f"{stats[(chain, 'dropped_cross_chain')]:,} copies of contracts on the other chain)")
    print("Report the duplicate percentages in the paper: they show how much "
          "random splits can leak.")


if __name__ == "__main__":
    main()
