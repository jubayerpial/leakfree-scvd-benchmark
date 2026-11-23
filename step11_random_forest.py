"""Step 11: Random Forest baseline - does accuracy drop over time, across chains,
and on real hacks?

Run:  python step11_random_forest.py                 # main-4 label, 5 seeds
      python step11_random_forest.py --label timestamp
      python step11_random_forest.py --seeds 1       # quick trial
Needs: data/corpus.jsonl.gz (step 10). CPU only, no GPU.

Model: token n-gram TF-IDF features (1-2 grams, top 20,000 by frequency,
fitted on the training set only) + Random Forest (300 trees, balanced
class weights). The decision threshold is tuned on the validation set
(best F1) and then fixed for every test set.

Settings
  RANDOM  train / validate / test on the same Ethereum contracts shuffled at
          random (how most papers evaluate) -> the optimistic reference
  TIME    train on Ethereum <= 2021, test on Ethereum 2022 and 2023 separately
  CHAIN   same model, tested on BSC
  HACKS   same model, scores for real hacked contracts (DeFiHackLabs) versus
          ordinary contracts of the same chain: ROC-AUC, and the share of hacks
          flagged vs the share of ordinary contracts flagged
Output: data/results/rf_<label>.csv (one row per seed and test set) and a summary.
"""
import argparse
import gzip
import json
import time
from collections import defaultdict

import numpy as np
from sklearn.ensemble import RandomForestClassifier
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics import average_precision_score, precision_recall_fscore_support, roc_auc_score

import config

RESULTS = config.DATA / "results"


def load(label):
    rows = []
    with gzip.open(config.DATA / "corpus.jsonl.gz", "rt") as f:
        for line in f:
            r = json.loads(line)
            r["y"] = r[label]
            rows.append(r)
    return rows


def best_threshold(y, p):
    best_t, best_f1 = 0.5, -1
    for t in np.unique(np.round(p, 3)):
        f1 = precision_recall_fscore_support(y, p >= t, average="binary", zero_division=0)[2]
        if f1 > best_f1:
            best_t, best_f1 = t, f1
    return best_t


def metrics(y, p, t):
    y = np.asarray(y)
    pr, rc, f1, _ = precision_recall_fscore_support(y, p >= t, average="binary", zero_division=0)
    both = len(set(y)) == 2
    return {"n": len(y), "positives": int(y.sum()), "precision": pr, "recall": rc, "f1": f1,
            "roc_auc": roc_auc_score(y, p) if both else float("nan"),
            "pr_auc": average_precision_score(y, p) if both else float("nan")}


class Setting:
    """Features are built once per setting (the slow part); only the forest
    is retrained for each seed."""

    def __init__(self, train, val, others):
        self.vec = TfidfVectorizer(token_pattern=r"\S+", lowercase=False, ngram_range=(1, 2),
                                   max_features=20000, min_df=3, sublinear_tf=True, dtype=np.float32)
        self.Xtr = self.vec.fit_transform([r["code"] for r in train])
        self.ytr = [r["y"] for r in train]
        self.X = {}
        for rows in [val, *others]:
            if rows and id(rows) not in self.X:
                self.X[id(rows)] = self.vec.transform([r["code"] for r in rows])
        self.val = val

    def fit(self, seed):
        clf = RandomForestClassifier(n_estimators=300, class_weight="balanced_subsample",
                                     n_jobs=-1, random_state=seed)
        clf.fit(self.Xtr, self.ytr)
        score = lambda rows: clf.predict_proba(self.X[id(rows)])[:, 1] if rows else np.array([])
        t = best_threshold(np.array([r["y"] for r in self.val]), score(self.val))
        return score, t


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--label", default="main4", choices=["main4", "timestamp", "loose", "strict"])
    ap.add_argument("--seeds", type=int, default=5)
    args = ap.parse_args()
    rows = load(args.label)
    by = defaultdict(list)
    for r in rows:
        by[r["split"]].append(r)
        if r["chain"] == "ethereum" and r["random_split"]:
            by["rand_" + r["random_split"]].append(r)
    print(f"Label '{args.label}'. Contracts: " + ", ".join(f"{k} {len(v):,}" for k, v in sorted(by.items())))

    tests_time = {
        "TIME eth 2022": [r for r in by["eth_test_time"] if r["year"] == "2022"],
        "TIME eth 2023": [r for r in by["eth_test_time"] if r["year"] == "2023"],
        "CHAIN bsc (all)": by["bsc_test"],
    }
    hacked = by["exploit"]
    hack_sets = {
        "HACKS eth": ([r for r in hacked if r["chain"] == "ethereum"], by["eth_test_time"]),
        "HACKS bsc": ([r for r in hacked if r["chain"] == "bsc"], by["bsc_test"]),
    }

    t0 = time.time()
    print("Building features (a few minutes)...")
    rand_set = Setting(by["rand_eth_train"], by["rand_eth_val"], [by["rand_eth_test_random"]])
    hack_lists = [x for pair in hack_sets.values() for x in pair]
    time_set = Setting(by["eth_train"], by["eth_val"], [*tests_time.values(), *hack_lists])
    print(f"Features ready in {time.time() - t0:.0f}s")

    out_rows = []
    for seed in range(args.seeds):
        t0 = time.time()
        # RANDOM: same Ethereum contracts, shuffled
        score, t = rand_set.fit(seed)
        m = metrics([r["y"] for r in by["rand_eth_test_random"]], score(by["rand_eth_test_random"]), t)
        out_rows.append({"seed": seed, "test": "RANDOM eth (shuffled)", **m})
        # TIME / CHAIN / HACKS: train on the past only
        score, t = time_set.fit(seed)
        for name, test in tests_time.items():
            out_rows.append({"seed": seed, "test": name, **metrics([r["y"] for r in test], score(test), t)})
        for name, (h, ordinary) in hack_sets.items():
            if not h:
                continue
            sh, so = score(h), score(ordinary)
            y = np.r_[np.ones(len(sh)), np.zeros(len(so))]
            s = np.r_[sh, so]
            out_rows.append({"seed": seed, "test": name, "n": len(y), "positives": len(sh),
                             "roc_auc": roc_auc_score(y, s),
                             "hacks_flagged": float(np.mean(sh >= t)),
                             "ordinary_flagged": float(np.mean(so >= t))})
        print(f"seed {seed} done in {time.time() - t0:.0f}s (threshold {t:.3f})")

    RESULTS.mkdir(exist_ok=True)
    keys = ["seed", "test", "n", "positives", "precision", "recall", "f1", "roc_auc", "pr_auc",
            "hacks_flagged", "ordinary_flagged"]
    path = RESULTS / f"rf_{args.label}.csv"
    with path.open("w") as f:
        f.write(",".join(keys) + "\n")
        for r in out_rows:
            f.write(",".join(str(round(r[k], 4)) if isinstance(r.get(k), float) else str(r.get(k, "")) for k in keys) + "\n")

    def ms(test, key):
        v = np.array([r[key] for r in out_rows if r["test"] == test and key in r], dtype=float)
        return (v.mean(), v.std()) if len(v) else (float("nan"), float("nan"))

    print(f"\nRandom Forest, label '{args.label}', mean ± std over {args.seeds} seed(s):")
    print(f"  {'test set':24s} {'F1':>13} {'ROC-AUC':>13} {'PR-AUC':>13}")
    ref = ms("RANDOM eth (shuffled)", "f1")[0]
    for test in ["RANDOM eth (shuffled)", *tests_time]:
        f1, auc, pr = ms(test, "f1"), ms(test, "roc_auc"), ms(test, "pr_auc")
        drop = "" if test.startswith("RANDOM") else f"   F1 change vs RANDOM: {100 * (f1[0] - ref) / ref:+.0f}%"
        print(f"  {test:24s} {f1[0]:6.3f}±{f1[1]:.3f} {auc[0]:6.3f}±{auc[1]:.3f} {pr[0]:6.3f}±{pr[1]:.3f}{drop}")
    print("\n  Real hacks vs ordinary contracts of the same chain:")
    for test in hack_sets:
        auc, hf, of = ms(test, "roc_auc"), ms(test, "hacks_flagged"), ms(test, "ordinary_flagged")
        if auc[0] == auc[0]:
            print(f"  {test:24s} ROC-AUC {auc[0]:.3f}±{auc[1]:.3f}   hacks flagged {100 * hf[0]:.0f}%  "
                  f"vs ordinary flagged {100 * of[0]:.0f}%")
    print(f"\nSaved {path}")


if __name__ == "__main__":
    main()
