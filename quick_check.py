"""Quick check of the paper's main result, from the released files only.

No source code, no API key, about one minute on a laptop:
    pip install -r requirements.txt
    python quick_check.py

It repeats exactly the DeFi-LR part of step 19 (same seed, same order of
contracts, same model choice by grouped cross-validation): train on exploits up
to 2024 with size-matched ordinary contracts, test on the 2025-26 exploits.
Inputs: data/corpus_index.csv.gz (the corpus without code: split, labels, size),
        data/defi_features.csv.gz, data/exploit_types.csv
It then compares its numbers with data/results/defi_model.csv, which the full
pipeline wrote. They should be identical.
"""
import csv
import gzip

import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

import config
from step16_robustness_bsc import matched_per_hack
from step19_defi_model import (K_NEG, TRAIN_END, grouped_folds, incident_boot, key, load_features, matrix,
                               nearest_by_size)

INTS = ("hacked", "main4", "timestamp", "loose", "strict", "size", "defi")


def load_index():
    path = config.DATA / "corpus_index.csv.gz"
    if not path.exists():
        raise SystemExit("data/corpus_index.csv.gz is missing.")
    with gzip.open(path, "rt", newline="") as fh:
        rows = list(csv.DictReader(fh))
    for r in rows:
        for c in INTS:
            if r.get(c, "") != "":
                r[c] = int(float(r[c]))
    return rows


def main():
    rng = np.random.default_rng(config.RANDOM_SEED)
    types = {(r["chain"], r["address"]): r for r in csv.DictReader((config.DATA / "exploit_types.csv").open())}
    F = load_features()
    rows = load_index()

    hacks = []
    for r in rows:
        t = types.get((r["chain"], r["address"])) if r["split"] == "exploit" else None
        if t and t["type"] != "EXCLUDE" and t.get("seen_in_training") != "1" and key(r) in F:
            r["incident"], r["date"], r["atype"] = t["incident"] or r["address"], t["date"], t["type"]
            hacks.append(r)
    train_h = [r for r in hacks if r["date"] <= TRAIN_END]
    test_h = [r for r in hacks if r["date"] > TRAIN_END]

    ordinary = [r for r in rows if r["split"] in ("eth_test_time", "bsc_test") and key(r) in F]
    half = rng.random(len(ordinary)) < 0.5
    pool_train = [r for r, h in zip(ordinary, half) if h]
    pool_eval = [r for r, h in zip(ordinary, half) if not h]
    negs = nearest_by_size(train_h, pool_train, K_NEG)
    print(f"Training: {len(train_h)} hacked contracts (incidents up to {TRAIN_END}) + {len(negs):,} size-matched "
          f"ordinary contracts")
    print(f"Testing:  {len(test_h)} hacked contracts (2025-2026) vs {len(pool_eval):,} ordinary contracts")

    tr = train_h + negs
    Xtr, ytr = matrix(tr, F), np.array([1] * len(train_h) + [0] * len(negs))
    groups = [r["incident"] if i < len(train_h) else "neg_" + r["address"] for i, r in enumerate(tr)]
    folds = grouped_folds(groups, 5, rng)

    def lr(C):
        return make_pipeline(StandardScaler(), LogisticRegression(C=C, max_iter=5000, class_weight="balanced"))

    best_c, best = None, -1
    for C in (0.01, 0.1, 1.0):
        aucs = []
        for k in range(5):
            m = lr(C).fit(Xtr[folds != k], ytr[folds != k])
            aucs.append(roc_auc_score(ytr[folds == k], m.predict_proba(Xtr[folds == k])[:, 1]))
        if np.mean(aucs) > best:
            best_c, best = C, np.mean(aucs)
    print(f"Regularisation chosen by cross-validation on the training period: C = {best_c}")
    model = lr(best_c).fit(Xtr, ytr)

    ev = test_h + pool_eval
    s = dict(zip(map(key, ev), model.predict_proba(matrix(ev, F))[:, 1]))
    f = lambda r: s[key(r)]
    pa = matched_per_hack(test_h, pool_eval, f, "bins1")
    pm = matched_per_hack(test_h, pool_eval, f, "nn50")
    a, alo, ahi, _ = incident_boot(pa, rng)
    m, mlo, mhi, _ = incident_boot(pm, rng)
    cut = {c: np.quantile([f(r) for r in pool_eval if r["chain"] == c], 0.8) for c in ("ethereum", "bsc")}
    caught = np.mean([f(h) > cut[h["chain"]] for h in test_h])
    got = {"auc_all": a, "auc_size_matched": m, "asm_lo": mlo, "asm_hi": mhi, "caught_top20": caught}

    print("\nDeFi-LR on the 2025-2026 exploits")
    print(f"  AUC against all ordinary contracts     {a:.3f} [{alo:.3f}-{ahi:.3f}]")
    print(f"  AUC against the 50 nearest by size     {m:.3f} [{mlo:.3f}-{mhi:.3f}]")
    print(f"  Hacked contracts in the top 20%        {caught:.0%}")

    ref = config.DATA / "results" / "defi_model.csv"
    if ref.exists():
        row = next((r for r in csv.DictReader(ref.open()) if r["method"] == "DeFi-LR (ours)"), None)
        if row:
            diffs = {k: abs(v - float(row[k])) for k, v in got.items()}
            same = all(d < 0.0006 for d in diffs.values())
            print("\nPublished (data/results/defi_model.csv): "
                  f"AUC {float(row['auc_all']):.3f}, size-matched {float(row['auc_size_matched']):.3f} "
                  f"[{float(row['asm_lo']):.3f}-{float(row['asm_hi']):.3f}], top 20% {float(row['caught_top20']):.0%}")
            print("MATCH: same numbers as the paper." if same else
                  "DIFFERENT: please open a GitHub issue with this output and your package versions.")


if __name__ == "__main__":
    main()
