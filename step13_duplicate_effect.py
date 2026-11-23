"""Step 13: how much do duplicate contracts inflate a random-split evaluation?

Run:  python step13_duplicate_effect.py
Needs: data/dedup.csv, data/corpus.jsonl.gz, and the Sanctuary folders under
/content (same as step 10). CPU only.

Ethereum contracts only. Each duplicate gets the label of its cluster's kept
copy (copies share their code, so they share Slither's verdict). Then the same
Random Forest as step 11 is evaluated with random 60/10/30 splits in three ways:
  CLEAN           one copy per cluster (what this benchmark does)
  WITH DUPLICATES every copy kept (what most published datasets do)
  WITH DUP., SAME SIZE  every copy kept, but subsampled to CLEAN's size, so
                  any gain comes from leakage, not from having more data
For WITH DUPLICATES it also reports the share of test contracts that have a
copy in the training set. To compare fairly, all three use the same text
source (the Sanctuary file) and the same vocabulary (fitted once on all
Ethereum code, without labels).
Output: data/results/duplicate_effect.csv and a summary.
"""
import csv
import gzip
import json
import time

import numpy as np
from sklearn.ensemble import RandomForestClassifier
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics import precision_recall_fscore_support, roc_auc_score

import config
import textnorm

SEEDS = 3


def best_threshold(y, p):
    best_t, best_f1 = 0.5, -1
    for t in np.unique(np.round(p, 3)):
        f1 = precision_recall_fscore_support(y, p >= t, average="binary", zero_division=0)[2]
        if f1 > best_f1:
            best_t, best_f1 = t, f1
    return best_t


def main():
    label = {}
    with gzip.open(config.DATA / "corpus.jsonl.gz", "rt") as f:
        for line in f:
            r = json.loads(line)
            if r["chain"] == "ethereum" and r["split"] != "exploit":
                label[r["address"]] = r["main4"]

    members, cluster_label = [], {}
    with (config.DATA / "dedup.csv").open() as f:
        for r in csv.DictReader(f):
            if r["chain"] != "ethereum":
                continue
            members.append(r)
            if r["keep"] == "True" and r["address"] in label:
                cluster_label[r["cluster_id"]] = label[r["address"]]

    rows = []
    for r in members:
        if r["cluster_id"] in cluster_label:
            try:
                code = textnorm.normalise(textnorm.read_source(r["path"]))[:400_000]
            except OSError:
                continue
            rows.append({"cluster": r["cluster_id"], "keep": r["keep"] == "True",
                         "y": cluster_label[r["cluster_id"]], "code": code})
    n_keep = sum(r["keep"] for r in rows)
    print(f"Ethereum contracts with a label: {len(rows):,} (incl. duplicates); {n_keep:,} after deduplication")
    if n_keep < 100:
        raise SystemExit("Too few contracts found: are the Sanctuary folders under /content? Run the setup cell.")

    t0 = time.time()
    vec = TfidfVectorizer(token_pattern=r"\S+", lowercase=False, ngram_range=(1, 2),
                          max_features=20000, min_df=3, sublinear_tf=True, dtype=np.float32)
    X = vec.fit_transform([r["code"] for r in rows])
    y = np.array([r["y"] for r in rows])
    clusters = np.array([r["cluster"] for r in rows])
    keep_idx = np.array([i for i, r in enumerate(rows) if r["keep"]])
    all_idx = np.arange(len(rows))
    print(f"Features ready in {time.time() - t0:.0f}s")

    out = []
    for seed in range(SEEDS):
        rng = np.random.default_rng(seed)
        setups = {
            "CLEAN (one copy each)": keep_idx,
            "WITH DUPLICATES": all_idx,
            "WITH DUPLICATES, same size": rng.choice(all_idx, size=len(keep_idx), replace=False),
        }
        for name, pool in setups.items():
            pool = rng.permutation(pool)
            n_tr, n_va = int(0.6 * len(pool)), int(0.1 * len(pool))
            tr, va, te = pool[:n_tr], pool[n_tr:n_tr + n_va], pool[n_tr + n_va:]
            clf = RandomForestClassifier(n_estimators=300, class_weight="balanced_subsample",
                                         n_jobs=-1, random_state=seed).fit(X[tr], y[tr])
            p = lambda ii: clf.predict_proba(X[ii])[:, 1]
            t = best_threshold(y[va], p(va))
            s = p(te)
            f1 = precision_recall_fscore_support(y[te], s >= t, average="binary", zero_division=0)[2]
            leaked = float(np.isin(clusters[te], clusters[tr]).mean())
            out.append({"seed": seed, "setup": name, "n": len(pool), "roc_auc": roc_auc_score(y[te], s),
                        "f1": f1, "test_with_copy_in_train": leaked})
        print(f"seed {seed} done")

    (config.DATA / "results").mkdir(exist_ok=True)
    path = config.DATA / "results" / "duplicate_effect.csv"
    with path.open("w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(out[0]))
        w.writeheader()
        w.writerows(out)

    print(f"\nRandom split, Ethereum, Random Forest (mean over {SEEDS} seeds):")
    print(f"  {'setup':30s} {'contracts':>9} {'ROC-AUC':>8} {'F1':>6}  test contracts with a copy in train")
    for name in ["CLEAN (one copy each)", "WITH DUPLICATES", "WITH DUPLICATES, same size"]:
        rs = [r for r in out if r["setup"] == name]
        m = lambda k: np.mean([r[k] for r in rs])
        print(f"  {name:30s} {int(m('n')):>9,} {m('roc_auc'):8.3f} {m('f1'):6.3f}  {100 * m('test_with_copy_in_train'):5.1f}%")
    print(f"\nSaved {path}")


if __name__ == "__main__":
    main()
