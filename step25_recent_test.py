"""
Step 25 - Test against ordinary contracts of the SAME ERA as the test exploits (2024-2026)

Uses the contracts collected by step 24. The model is trained exactly as in step 19 (exploits up
to 2024 + size-matched ordinary contracts from before mid-2023) and then has to separate the
2025-26 exploits from ordinary contracts deployed in 2024-2026, which it has never seen and which
come from the same years as the exploits. If the detector had only learned "old code vs new code",
it would fail here.

Before testing, the new contracts are de-duplicated in the same way as the benchmark (SHA-256 of
the normalised code + MinHash, Jaccard >= 0.90): a new contract is dropped if it copies any
contract already in the corpus (benchmark or exploit) or an earlier new contract.

Run:  python step25_recent_test.py            (about 15-30 minutes; needs step 24 first)
Writes: data/results/recent_ordinary.csv, data/results/recent_dedup.csv
"""
import csv
import hashlib
from collections import Counter, defaultdict

import numpy as np

import config
import step18_defi_features as s18
import textnorm as tn
from step10_build_corpus import MAX_CHARS, source_text
from step14_exploit_analysis import load_corpus
from step15_trivial_baselines import size_and_defi
from step16_robustness_bsc import matched_per_hack
from step19_defi_model import K_NEG, incident_boot, key, load_features, matrix, nearest_by_size
from step23_rolling_generic import fit_with_cv, generic_features, lr_l1, lr_l2

BANDS = 16
METHODS = ["DeFi-LR (ours)", "Design-free LR", "DeFi words", "Size"]


def signature(norm, perms):
    return tn.minhash(tn.shingle_hashes(tn.abstract_tokens(tn.tokens(norm)), config.SHINGLE_SIZE), perms)


def load_recent():
    out = []
    for chain in config.CHAIN_IDS:
        p = config.DATA / "recent" / f"{chain}_index.csv"
        if not p.exists():
            continue
        for r in csv.DictReader(p.open()):
            if r["verified"] == "1":
                out.append({"chain": chain, "address": r["address"], "date": r["date"],
                            "timestamp": int(r["timestamp"]), "split": "recent"})
    return out


KEPT = config.DATA / "recent" / "kept.csv"


def dedup_recent(rows, types, recent):
    """Drop recent contracts that copy corpus code or each other; save the kept list."""
    # ---- de-duplicate the recent contracts against the corpus and against each other ----------
    perms = tn.make_perms(config.MINHASH_PERMUTATIONS, config.RANDOM_SEED)
    per_band = config.MINHASH_PERMUTATIONS // BANDS
    corpus_addr = {(r["chain"], r["address"]) for r in rows} | set(types)
    print("Fingerprinting the corpus (MinHash)...")
    old_sha, buckets = set(), defaultdict(list)
    old_sigs = []
    for r in rows:
        old_sha.add(hashlib.sha256(r["code"].encode()).hexdigest())
        s = signature(r["code"], perms)
        old_sigs.append(s)
        for b in range(BANDS):
            buckets[(b, s[b * per_band:(b + 1) * per_band].tobytes())].append(len(old_sigs) - 1)

    print("Checking the recent contracts...")
    recent.sort(key=lambda r: r["timestamp"])               # earliest copy is the one kept
    stats = Counter()
    kept, new_sha, new_sigs = [], set(), []
    for r in recent:
        if (r["chain"], r["address"]) in corpus_addr:
            stats["already in corpus"] += 1
            continue
        text, origin = source_text(r["chain"], r["address"], "")
        norm = tn.normalise(text)[:MAX_CHARS] if text else ""
        if not norm:
            stats["no source"] += 1
            continue
        h = hashlib.sha256(norm.encode()).hexdigest()
        if h in old_sha:
            stats["exact copy of corpus code"] += 1
            continue
        if h in new_sha:
            stats["exact copy of another recent contract"] += 1
            continue
        s = signature(norm, perms)
        cand = {i for b in range(BANDS) for i in buckets.get((b, s[b * per_band:(b + 1) * per_band].tobytes()), [])}
        if any(tn.jaccard_estimate(s, old_sigs[i]) >= config.NEAR_DUP_THRESHOLD for i in cand):
            stats["near copy of corpus code"] += 1
            continue
        if any(tn.jaccard_estimate(s, t) >= config.NEAR_DUP_THRESHOLD for t in new_sigs):
            stats["near copy of another recent contract"] += 1
            continue
        new_sha.add(h)
        new_sigs.append(s)
        r["code"], r["year"] = norm, r["date"][:4]
        kept.append(r)
    stats["kept"] = len(kept)
    out_dir = config.DATA / "results"
    out_dir.mkdir(exist_ok=True)
    with (out_dir / "recent_dedup.csv").open("w", newline="") as fh:
        w = csv.writer(fh)
        w.writerow(["outcome", "contracts"])
        for k in ("already in corpus", "no source", "exact copy of corpus code", "near copy of corpus code",
                  "exact copy of another recent contract", "near copy of another recent contract", "kept"):
            w.writerow([k, stats[k]])
            print(f"  {k:40s} {stats[k]:6,}")
    print(f"  kept per chain and year: {sorted(Counter((r['chain'], r['year']) for r in kept).items())}")
    with KEPT.open("w", newline="") as fh:
        w = csv.writer(fh)
        w.writerow(["chain", "address", "date", "timestamp"])
        for r in kept:
            w.writerow([r["chain"], r["address"], r["date"], r["timestamp"]])
    return kept


def load_kept():
    """The kept recent contracts saved by dedup_recent, with their normalised code."""
    kept = []
    for r in csv.DictReader(KEPT.open()):
        text, _ = source_text(r["chain"], r["address"], "")
        kept.append({"chain": r["chain"], "address": r["address"], "date": r["date"], "split": "recent",
                     "timestamp": int(r["timestamp"]), "year": r["date"][:4],
                     "code": tn.normalise(text)[:MAX_CHARS]})
    return kept


def main():
    rng = np.random.default_rng(config.RANDOM_SEED)
    types = {(r["chain"], r["address"]): r for r in csv.DictReader((config.DATA / "exploit_types.csv").open())}
    F = load_features()
    rows = load_corpus()
    size_and_defi(rows)
    recent = load_recent()
    if not recent:
        raise SystemExit("No recent contracts found. Run step 24 first.")
    print(f"Verified recent contracts from step 24: {len(recent):,} "
          f"({dict(Counter(r['chain'] for r in recent))})")

    kept = dedup_recent(rows, types, recent)
    out_dir = config.DATA / "results"

    size_and_defi(kept)
    G = {}
    for r in kept:
        f = s18.features(r["code"])
        F[key(r)] = {c: round(float(f[c]), 4) for c in s18.COLUMNS}   # every column, as in step 18
        G[key(r)] = generic_features(r["code"])

    # ---- train exactly as step 19 ----------------------------------------------------------------
    hacks = []
    for r in rows:
        t = types.get((r["chain"], r["address"])) if r["split"] == "exploit" else None
        if t and t["type"] != "EXCLUDE" and t.get("seen_in_training") != "1" and key(r) in F:
            r["incident"], r["date"] = t["incident"] or r["address"], t["date"]
            hacks.append(r)
    ordinary = [r for r in rows if r["split"] in ("eth_test_time", "bsc_test") and key(r) in F]
    half = rng.random(len(ordinary)) < 0.5
    state = rng.bit_generator.state

    def fresh():
        g = np.random.default_rng()
        g.bit_generator.state = state
        return g

    boot = np.random.default_rng(config.RANDOM_SEED + 2)
    pool_train = [r for r, h in zip(ordinary, half) if h]
    pool_eval = [r for r, h in zip(ordinary, half) if not h]
    train_h = [h for h in hacks if h["date"] <= "2024-12-31"]
    test_h = [h for h in hacks if h["date"] > "2024-12-31"]
    for r in ordinary + hacks:
        if key(r) not in G:
            G[key(r)] = generic_features(r["code"])
    negs = nearest_by_size(train_h, pool_train, K_NEG)
    tr = train_h + negs
    y = np.array([1] * len(train_h) + [0] * len(negs))
    groups = [r["incident"] if i < len(train_h) else "neg_" + r["address"] for i, r in enumerate(tr)]
    hand, c_hand = fit_with_cv(matrix(tr, F), y, groups, fresh(), lr_l2, (0.01, 0.1, 1.0))
    gen, c_gen = fit_with_cv(np.array([G[key(r)] for r in tr]), y, groups, fresh(), lr_l1,
                             (0.003, 0.01, 0.03, 0.1, 0.3, 1.0))
    ev = test_h + pool_eval + kept
    s_hand = dict(zip(map(key, ev), hand.predict_proba(matrix(ev, F))[:, 1]))
    s_gen = dict(zip(map(key, ev), gen.predict_proba(np.array([G[key(r)] for r in ev]))[:, 1]))
    scorers = {"DeFi-LR (ours)": lambda r: s_hand[key(r)], "Design-free LR": lambda r: s_gen[key(r)],
               "DeFi words": lambda r: r["defi"], "Size": lambda r: r["size"]}

    # ---- test against three pools of ordinary contracts -------------------------------------------
    pools = [("Paper pool (deployed before mid-2023)", pool_eval),
             ("Recent pool (deployed 2024-2026)", kept),
             ("Recent pool, deployed 2025-2026 only", [r for r in kept if r["year"] >= "2025"])]
    results, per_store = [], {}
    for name, pool in pools:
        chains = {r["chain"] for r in pool}
        th = [h for h in test_h if h["chain"] in chains]
        if len(pool) < 200 or not th:
            print(f"\n{name}: skipped ({len(pool)} ordinary contracts, {len(th)} exploits)")
            continue
        print(f"\n{name}: {len(th)} exploits from 2025-26 vs {len(pool):,} ordinary contracts "
              f"(chains: {', '.join(sorted(chains))})")
        for m in METHODS:
            per = matched_per_hack(th, pool, scorers[m], "nn50")
            per_store[(name, m)] = per
            a, lo, hi, _ = incident_boot(per, boot)
            results.append([name, m, len(th), len(pool), round(a, 3), round(lo, 3), round(hi, 3), ""])
            print(f"  {m:16s} size-matched AUC {a:.3f} [{lo:.3f}-{hi:.3f}]")
        for b_m in ("DeFi words", "Size"):
            d, lo, hi, p = incident_boot(per_store[(name, "DeFi-LR (ours)")], boot, paired=per_store[(name, b_m)])
            results.append([name, f"DeFi-LR (ours) minus {b_m}", len(th), len(pool), round(d, 3), round(lo, 3),
                            round(hi, 3), f"{p:.4f}"])
            print(f"  DeFi-LR minus {b_m}: {d:+.3f} [{lo:+.3f}, {hi:+.3f}], p = {p:.4f}")

    # era check: how much newer Solidity syntax (>= 0.8) each group uses
    era = lambda grp: np.mean([F[key(r)]["era_08"] > 0 for r in grp]) if grp else float("nan")
    print(f"\nShare using Solidity >= 0.8 syntax: paper pool {era(pool_eval):.0%}, recent pool {era(kept):.0%}, "
          f"2025-26 exploits {era(test_h):.0%}")
    results.append(["era check", "share with Solidity >= 0.8 syntax: paper pool / recent pool / test exploits",
                    "", "", round(era(pool_eval), 3), round(era(kept), 3), round(era(test_h), 3), ""])
    with (out_dir / "recent_ordinary.csv").open("w", newline="") as fh:
        w = csv.writer(fh)
        w.writerow(["ordinary_pool", "method", "test_exploits", "ordinary", "auc_size_matched", "lo", "hi", "p"])
        w.writerows(results)
    print(f"\nSaved {out_dir / 'recent_ordinary.csv'} and recent_dedup.csv")


if __name__ == "__main__":
    main()
