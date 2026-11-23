"""
Step 19 - Our method: learn from real hacks with DeFi-behaviour features

Honest time split
  TRAIN  hacked contracts from incidents up to 2024-12-31
  TEST   hacked contracts from incidents in 2025-2026 (never seen while building or tuning)
  Ordinary contracts (Ethereum 2022-23 and BSC test sets) are split at random in half:
  one half supplies training negatives, the other half is only used for evaluation.

Training negatives are SIZE-MATCHED: for each training hack, the 50 ordinary contracts of
the same chain closest in size. So the model cannot learn "big contract = hacked" and must
use what the contract does.

Models (fixed before looking at the test hacks)
  DeFi-LR   logistic regression on log-scaled DeFi-behaviour features (primary)
            C chosen by 5-fold cross-validation on the training period, grouped by incident
  DeFi-GBM  gradient-boosted trees, same features (secondary)
  Risk sum  no training: number of risky combinations (R_*) in open functions

Compared on the same test hacks and the same evaluation contracts with:
  Size, DeFi words, Slither (main-4), Random Forest (main-4 and strict labels), CodeBERT.

Metrics: AUC vs all evaluation contracts, AUC vs the 50 nearest by size, share caught in
the top 20%; 95% CIs and paired differences by resampling incidents.

Output: data/results/defi_model.csv, defi_model_pairs.csv, defi_model_coefficients.csv,
        data/defi_model_scores.csv, data/figures/fig8_method.png/.pdf
Run step 18 first.
"""
import csv
import gzip
from collections import defaultdict

import numpy as np
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

import config
from step14_exploit_analysis import COLORS, INK, MUTED, GRID, load_corpus, save, style
from step15_trivial_baselines import size_and_defi
from step16_robustness_bsc import matched_per_hack
from step17_labels_sensitivity import build_models, cb_scores_for, fig3_redraw, rf_scores_for
from step18_defi_features import COLUMNS

TRAIN_END = "2024-12-31"
K_NEG = 50
N_BOOT = 2000
FEATS = [c for c in COLUMNS if c != "era_08"]


def key(r):
    return (r["split"], r["chain"], r["address"])


def load_features():
    path = config.DATA / "defi_features.csv.gz"
    if not path.exists():
        raise SystemExit("Run step 18 first (data/defi_features.csv.gz is missing).")
    out = {}
    with gzip.open(path, "rt") as fh:
        for r in csv.DictReader(fh):
            out[(r["split"], r["chain"], r["address"])] = {c: float(r[c]) for c in COLUMNS}
    return out


def matrix(rows, F):
    X = np.array([[F[key(r)][c] for c in FEATS] for r in rows], dtype=float)
    X[:, :] = np.log1p(np.clip(X, 0, None))
    return X


def nearest_by_size(hacks, pool, k):
    by = defaultdict(list)
    for r in pool:
        by[r["chain"]].append(r)
    chosen = {}
    for h in hacks:
        cand = by[h["chain"]]
        d = np.abs(np.log1p(np.array([r["size"] for r in cand])) - np.log1p(h["size"]))
        for i in np.argsort(d)[:k]:
            chosen[key(cand[i])] = cand[i]
    return list(chosen.values())


def grouped_folds(groups, k, rng):
    uniq = np.array(sorted(set(groups)))
    rng.shuffle(uniq)
    fold_of = {g: i % k for i, g in enumerate(uniq)}
    return np.array([fold_of[g] for g in groups])


def incident_boot(per, rng, paired=None):
    """per: list of (value, incident). paired: second list in the same order -> CI of difference."""
    inc = defaultdict(list)
    for i, (_, g) in enumerate(per):
        inc[g].append(i)
    groups = list(inc.values())
    a = np.array([v for v, _ in per])
    b = np.array([v for v, _ in paired]) if paired else None
    stats = []
    for _ in range(N_BOOT):
        idx = [i for j in rng.integers(0, len(groups), len(groups)) for i in groups[j]]
        stats.append(a[idx].mean() - (b[idx].mean() if b is not None else 0))
    point = a.mean() - (b.mean() if b is not None else 0)
    lo, hi = np.percentile(stats, [2.5, 97.5])
    p = None
    if b is not None:
        stats = np.array(stats)
        p = min(1.0, 2 * min(np.mean(stats <= 0), np.mean(stats >= 0)))
    return point, lo, hi, p


def main():
    rng = np.random.default_rng(config.RANDOM_SEED)
    types = {(r["chain"], r["address"]): r for r in csv.DictReader((config.DATA / "exploit_types.csv").open())}
    F = load_features()
    rows = load_corpus()
    size_and_defi(rows)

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
    print(f"Hacks: {len(train_h)} for training (<= {TRAIN_END}, {len({r['incident'] for r in train_h})} incidents), "
          f"{len(test_h)} for testing (2025-2026, {len({r['incident'] for r in test_h})} incidents)")
    print(f"Ordinary contracts: {len(pool_train):,} training half ({len(negs):,} size-matched negatives used), "
          f"{len(pool_eval):,} evaluation half")

    # ---- train
    tr = train_h + negs
    Xtr, ytr = matrix(tr, F), np.array([1] * len(train_h) + [0] * len(negs))
    groups = [r["incident"] if i < len(train_h) else "neg_" + r["address"] for i, r in enumerate(tr)]
    folds = grouped_folds(groups, 5, rng)
    w = np.where(ytr == 1, len(ytr) / (2 * ytr.sum()), len(ytr) / (2 * (len(ytr) - ytr.sum())))

    def lr(C):
        return make_pipeline(StandardScaler(), LogisticRegression(C=C, max_iter=5000, class_weight="balanced"))

    def gbm():
        return HistGradientBoostingClassifier(max_depth=3, learning_rate=0.05, max_iter=200,
                                              l2_regularization=1.0, min_samples_leaf=20, random_state=0)

    print("\nCross-validation on the training period only (grouped by incident), ROC-AUC:")
    best_c, best = None, -1
    for C in (0.01, 0.1, 1.0):
        aucs = []
        for k in range(5):
            m = lr(C).fit(Xtr[folds != k], ytr[folds != k])
            aucs.append(roc_auc_score(ytr[folds == k], m.predict_proba(Xtr[folds == k])[:, 1]))
        print(f"  DeFi-LR  C={C:<5}  {np.mean(aucs):.3f} ± {np.std(aucs):.3f}")
        if np.mean(aucs) > best:
            best_c, best = C, np.mean(aucs)
    aucs = []
    for k in range(5):
        m = gbm().fit(Xtr[folds != k], ytr[folds != k], sample_weight=w[folds != k])
        aucs.append(roc_auc_score(ytr[folds == k], m.predict_proba(Xtr[folds == k])[:, 1]))
    print(f"  DeFi-GBM          {np.mean(aucs):.3f} ± {np.std(aucs):.3f}")
    print(f"  -> DeFi-LR uses C={best_c}")

    lr_model = lr(best_c).fit(Xtr, ytr)
    gbm_model = gbm().fit(Xtr, ytr, sample_weight=w)

    coef = lr_model[-1].coef_[0]
    order = np.argsort(-np.abs(coef))
    print("\nDeFi-LR: strongest features (standardised coefficients; + means more likely hacked):")
    with (config.DATA / "results" / "defi_model_coefficients.csv").open("w", newline="") as fh:
        wr = csv.writer(fh)
        wr.writerow(["feature", "coefficient"])
        for i in order:
            wr.writerow([FEATS[i], round(coef[i], 4)])
    for i in order[:10]:
        print(f"  {FEATS[i]:24s} {coef[i]:+.2f}")

    # ---- scores for every method
    ev = test_h + pool_eval
    Xev = matrix(ev, F)
    scores = {
        "DeFi-LR (ours)": dict(zip(map(key, ev), lr_model.predict_proba(Xev)[:, 1])),
        "DeFi-GBM (ours)": dict(zip(map(key, ev), gbm_model.predict_proba(Xev)[:, 1])),
        "Risk sum (ours, no training)": {key(r): F[key(r)]["risk_total"] for r in ev},
        "Size (tokens)": {key(r): r["size"] for r in ev},
        "DeFi words": {key(r): r["defi"] for r in ev},
        "Slither (main-4)": {key(r): r["main4"] for r in ev},
        "Era check (0.8 syntax)": {key(r): F[key(r)]["era_08"] for r in ev},
    }
    st, by, others, X = build_models(rows)
    for label, name in (("main4", "Random Forest (main-4)"), ("strict", "Random Forest (strict)")):
        if sum(r[label] for r in by["eth_train"]) < 30:
            print(f"{name}: too few training positives, skipped")
            continue
        print(f"Training {name}...")
        scores[name] = rf_scores_for(st, by, others, label, 1)[0]
    if X is not None:
        scores["CodeBERT (main-4)"] = cb_scores_for(rows, X, "main4")

    # ---- evaluate on 2025-2026 hacks
    print(f"\nTEST: {len(test_h)} hacked contracts from 2025-2026 vs {len(pool_eval):,} evaluation contracts")
    print(f"  {'method':30s} {'AUC (all)':>22s} {'AUC (50 nearest size)':>24s} {'caught top 20%':>15s}")
    per_matched, results = {}, []
    cut = {}
    for name, s in scores.items():
        f = lambda r, s=s: s[key(r)]
        pa = matched_per_hack(test_h, pool_eval, f, "bins1")
        pm = matched_per_hack(test_h, pool_eval, f, "nn50")
        per_matched[name] = pm
        a, alo, ahi, _ = incident_boot(pa, rng)
        m, mlo, mhi, _ = incident_boot(pm, rng)
        caught = []
        for c in ("ethereum", "bsc"):
            vals = [f(r) for r in pool_eval if r["chain"] == c]
            cut[c] = np.quantile(vals, 0.8)
        caught = np.mean([f(h) > cut[h["chain"]] for h in test_h])
        print(f"  {name:30s} {a:.3f} [{alo:.3f}-{ahi:.3f}]   {m:.3f} [{mlo:.3f}-{mhi:.3f}]   {caught:12.0%}")
        results.append({"method": name, "auc_all": round(a, 4), "auc_all_lo": round(alo, 4), "auc_all_hi": round(ahi, 4),
                        "auc_size_matched": round(m, 4), "asm_lo": round(mlo, 4), "asm_hi": round(mhi, 4),
                        "caught_top20": round(caught, 4), "n_test_hacks": len(test_h)})
    with (config.DATA / "results" / "defi_model.csv").open("w", newline="") as fh:
        wr = csv.DictWriter(fh, fieldnames=list(results[0]))
        wr.writeheader()
        wr.writerows(results)

    print("\nPAIRED comparison, size-matched AUC (ours minus other; CI and p from incident resampling):")
    pairs = []
    for ours in ("DeFi-LR (ours)", "DeFi-GBM (ours)", "Risk sum (ours, no training)"):
        for other in ("DeFi words", "Random Forest (strict)", "Random Forest (main-4)", "CodeBERT (main-4)",
                      "Slither (main-4)", "Size (tokens)"):
            if other not in per_matched:
                continue
            d, lo, hi, p = incident_boot(per_matched[ours], rng, paired=per_matched[other])
            print(f"  {ours:28s} vs {other:24s} {d:+.3f} [{lo:+.3f} to {hi:+.3f}]  p={p:.3f}")
            pairs.append({"ours": ours, "other": other, "diff": round(d, 4), "lo": round(lo, 4), "hi": round(hi, 4),
                          "p": round(p, 4)})
    with (config.DATA / "results" / "defi_model_pairs.csv").open("w", newline="") as fh:
        wr = csv.DictWriter(fh, fieldnames=list(pairs[0]))
        wr.writeheader()
        wr.writerows(pairs)

    with (config.DATA / "defi_model_scores.csv").open("w", newline="") as fh:
        wr = csv.writer(fh)
        wr.writerow(["chain", "address", "incident", "date", "type", "defi_lr", "defi_gbm", "risk_sum"])
        for r in test_h:
            wr.writerow([r["chain"], r["address"], r["incident"], r["date"], r["atype"],
                         round(scores["DeFi-LR (ours)"][key(r)], 4), round(scores["DeFi-GBM (ours)"][key(r)], 4),
                         scores["Risk sum (ours, no training)"][key(r)]])

    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
        plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 9})
        print("\nFigures:")
        fig8(plt, results)
        fig3_redraw(plt)
    except ImportError:
        print("matplotlib not installed: figures skipped")
    print("\nSaved data/results/defi_model.csv, defi_model_pairs.csv, defi_model_coefficients.csv")


def fig8(plt, results):
    show = [r for r in results if not r["method"].startswith("Era")]
    show.sort(key=lambda r: r["auc_size_matched"])
    fig, ax = plt.subplots(figsize=(6.8, 0.42 * len(show) + 1.3))
    style(ax)
    ax.grid(axis="y", visible=False)
    ax.grid(axis="x", color=GRID, linewidth=0.8)
    y = np.arange(len(show))
    ax.axvline(0.5, color=MUTED, linestyle=(0, (4, 3)), linewidth=1)
    for i, r in enumerate(show):
        ours = "ours" in r["method"]
        col = "#eb6834" if ours else ("#a68a2a" if r["method"] == "DeFi words" else "#7a7a74")
        ax.errorbar(r["auc_size_matched"], i, xerr=[[r["auc_size_matched"] - r["asm_lo"]], [r["asm_hi"] - r["auc_size_matched"]]],
                    fmt="D" if ours else "o", ms=7 if ours else 6, color=col, ecolor=col, elinewidth=1.4, capsize=3,
                    markeredgecolor="white", markeredgewidth=1, zorder=3)
    ax.set_yticks(y, [r["method"] for r in show])
    for t, r in zip(ax.get_yticklabels(), show):
        if "ours" in r["method"]:
            t.set_fontweight("bold")
    ax.set_xlabel("ROC-AUC on 2025-2026 hacks vs contracts of the same size (95% CI)", color=INK)
    ax.text(0.5, len(show) - 0.4, " chance", fontsize=8, color=MUTED, va="bottom")
    save(fig, "fig8_method")
    plt.close(fig)


if __name__ == "__main__":
    main()
