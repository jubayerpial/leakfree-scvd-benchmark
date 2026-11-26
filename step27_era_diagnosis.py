"""
Step 27 - Is DeFi-LR's advantage an era effect? (diagnosis after step 25)

Step 25 found: against ordinary contracts from before mid-2023 DeFi-LR scores 0.726, but against
ordinary Ethereum contracts deployed in 2024-2026 only about 0.59. Two explanations are possible:
  1. Chain: the 2024-26 test uses only the 51 Ethereum exploits (the new contracts are Ethereum
     only). DeFi-LR may simply be weaker on Ethereum exploits, whatever the era.
  2. Era: the model was trained with ordinary contracts from before mid-2023 only, so it may have
     learned "newer-looking code = exploit".
This step separates the two:
  E1  Ethereum 2025-26 exploits vs OLD Ethereum ordinary contracts   (same chain, older era)
  E2  Ethereum 2025-26 exploits vs ordinary contracts deployed 2025-26 (same chain, same era)
with three ways of training (all on exploits up to 2024 only):
  M1  as in the paper: negatives from old ordinary contracts
  M2  era-mixed: the M1 negatives + all recent contracts deployed in 2024
  M3  era-matched, Ethereum only: Ethereum exploits up to 2024 + size-matched recent 2024 contracts
Contracts deployed in 2024 are used only for training, those from 2025-26 only for testing.
It also prints which features carry the era: their averages in the old pool, the recent pool
and the exploits.

Run:  python step27_era_diagnosis.py     (about 5 minutes if step 25 saved data/recent/kept.csv,
                                          otherwise it first redoes step 25's de-duplication)
Writes: data/results/era_diagnosis.csv
"""
import csv

import numpy as np

import config
import step18_defi_features as s18
from step14_exploit_analysis import load_corpus
from step15_trivial_baselines import size_and_defi
from step16_robustness_bsc import matched_per_hack
from step19_defi_model import FEATS, K_NEG, incident_boot, key, load_features, matrix, nearest_by_size
from step23_rolling_generic import fit_with_cv, generic_features, lr_l1, lr_l2
from step25_recent_test import KEPT, dedup_recent, load_kept, load_recent


def main():
    types = {(r["chain"], r["address"]): r for r in csv.DictReader((config.DATA / "exploit_types.csv").open())}
    F = load_features()
    rows = load_corpus()
    size_and_defi(rows)
    if KEPT.exists():
        kept = load_kept()
        print(f"Recent contracts (kept by step 25): {len(kept):,}")
    else:
        print("data/recent/kept.csv not found: redoing step 25's de-duplication (about 15 minutes)")
        kept = dedup_recent(rows, types, load_recent())
    kept = [r for r in kept if r["code"]]
    size_and_defi(kept)
    G = {}
    for r in kept:
        f = s18.features(r["code"])
        F[key(r)] = {c: round(float(f[c]), 4) for c in s18.COLUMNS}
        G[key(r)] = generic_features(r["code"])

    rng = np.random.default_rng(config.RANDOM_SEED)
    hacks = []
    for r in rows:
        t = types.get((r["chain"], r["address"])) if r["split"] == "exploit" else None
        if t and t["type"] != "EXCLUDE" and t.get("seen_in_training") != "1" and key(r) in F:
            r["incident"], r["date"] = t["incident"] or r["address"], t["date"]
            hacks.append(r)
    ordinary = [r for r in rows if r["split"] in ("eth_test_time", "bsc_test") and key(r) in F]
    half = rng.random(len(ordinary)) < 0.5                       # the same halves as step 19
    state = rng.bit_generator.state

    def fresh():
        g = np.random.default_rng()
        g.bit_generator.state = state
        return g

    boot = np.random.default_rng(config.RANDOM_SEED + 4)
    pool_train = [r for r, h in zip(ordinary, half) if h]
    pool_eval = [r for r, h in zip(ordinary, half) if not h]
    for r in hacks + ordinary:
        if key(r) not in G:
            G[key(r)] = generic_features(r["code"])
    train_h = [h for h in hacks if h["date"] <= "2024-12-31"]
    test_eth = [h for h in hacks if h["date"] > "2024-12-31" and h["chain"] == "ethereum"]
    recent24 = [r for r in kept if r["year"] == "2024"]
    recent2526 = [r for r in kept if r["year"] >= "2025"]
    old_eth_eval = [r for r in pool_eval if r["chain"] == "ethereum"]
    print(f"Ethereum test exploits 2025-26: {len(test_eth)} | old Ethereum ordinary (test half): "
          f"{len(old_eth_eval):,} | recent 2024 (training only): {len(recent24)} | recent 2025-26 (test only): "
          f"{len(recent2526)}")

    def train(hk, negs):
        tr = hk + negs
        y = np.array([1] * len(hk) + [0] * len(negs))
        groups = [r["incident"] if i < len(hk) else "neg_" + r["address"] for i, r in enumerate(tr)]
        hand, c1 = fit_with_cv(matrix(tr, F), y, groups, fresh(), lr_l2, (0.01, 0.1, 1.0))
        gen, c2 = fit_with_cv(np.array([G[key(r)] for r in tr]), y, groups, fresh(), lr_l1,
                              (0.003, 0.01, 0.03, 0.1, 0.3, 1.0))
        return hand, gen

    old_negs = nearest_by_size(train_h, pool_train, K_NEG)
    eth_train = [h for h in train_h if h["chain"] == "ethereum"]
    models = {
        "M1 paper training": train(train_h, old_negs),
        "M2 era-mixed training": train(train_h, old_negs + recent24),
        "M3 era-matched, Ethereum only": train(eth_train, nearest_by_size(eth_train, recent24, K_NEG)),
    }
    print(f"Training: M1 {len(train_h)} exploits + {len(old_negs):,} old negatives; "
          f"M2 + {len(recent24)} recent 2024 negatives; M3 {len(eth_train)} Ethereum exploits + recent 2024 negatives")

    ev = test_eth + old_eth_eval + recent2526
    scorers = {}
    for name, (hand, gen) in models.items():
        sh = dict(zip(map(key, ev), hand.predict_proba(matrix(ev, F))[:, 1]))
        sg = dict(zip(map(key, ev), gen.predict_proba(np.array([G[key(r)] for r in ev]))[:, 1]))
        scorers[f"DeFi-LR | {name}"] = lambda r, s=sh: s[key(r)]
        scorers[f"Design-free | {name}"] = lambda r, s=sg: s[key(r)]
    scorers["DeFi words"] = lambda r: r["defi"]
    scorers["Size"] = lambda r: r["size"]

    out = []
    for ename, pool in (("E1 Ethereum exploits vs OLD Ethereum ordinary", old_eth_eval),
                        ("E2 Ethereum exploits vs ordinary deployed 2025-26", recent2526)):
        print(f"\n{ename}: {len(test_eth)} exploits vs {len(pool):,} ordinary contracts")
        per = {}
        for m, f in scorers.items():
            per[m] = matched_per_hack(test_eth, pool, f, "nn50")
            a, lo, hi, _ = incident_boot(per[m], boot)
            out.append([ename, m, len(test_eth), len(pool), round(a, 3), round(lo, 3), round(hi, 3), ""])
            print(f"  {m:42s} {a:.3f} [{lo:.3f}-{hi:.3f}]")
        for m in [k for k in scorers if k.startswith("DeFi-LR")]:
            for b in ("DeFi words", "Size"):
                d, lo, hi, p = incident_boot(per[m], boot, paired=per[b])
                out.append([ename, f"{m} minus {b}", len(test_eth), len(pool), round(d, 3), round(lo, 3),
                            round(hi, 3), f"{p:.4f}"])
                print(f"  {m} minus {b}: {d:+.3f} [{lo:+.3f}, {hi:+.3f}], p = {p:.4f}")

    # which features carry the era? (largest coefficients of the paper model)
    hand = models["M1 paper training"][0]
    coef = hand[-1].coef_[0]
    top = np.argsort(-np.abs(coef))[:10]
    print("\nLargest DeFi-LR (M1) features: average value in old pool | recent 2025-26 pool | 2025-26 Ethereum exploits")
    mean = lambda grp, c: np.mean([F[key(r)][c] for r in grp]) if grp else float("nan")
    for i in top:
        c = FEATS[i]
        vals = (mean(old_eth_eval, c), mean(recent2526, c), mean(test_eth, c))
        print(f"  {c:24s} coef {coef[i]:+.2f} | {vals[0]:7.2f} | {vals[1]:7.2f} | {vals[2]:7.2f}")
        out.append(["feature means", c, "", "", round(float(coef[i]), 3), round(vals[0], 3), round(vals[1], 3),
                    round(vals[2], 3)])

    res = config.DATA / "results"
    res.mkdir(exist_ok=True)
    with (res / "era_diagnosis.csv").open("w", newline="") as fh:
        w = csv.writer(fh)
        w.writerow(["test", "method", "exploits", "ordinary", "auc_or_diff", "lo", "hi", "p"])
        w.writerows(out)
    print(f"\nSaved {res / 'era_diagnosis.csv'}")


if __name__ == "__main__":
    main()
