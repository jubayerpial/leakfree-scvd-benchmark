"""
Step 20 - Is our method's result real? Shortcut checks, stability and ablation.

The primary model (DeFi-LR, C = 0.01 as chosen in step 19) is retrained exactly as in
step 19 and tested on the same 2025-2026 hacks. Then:

Check 1  DeFi-protocol shortcut: each test hack is compared only with the 50 evaluation
         contracts of its chain that are closest in BOTH size and amount of DeFi
         vocabulary. If the model only recognised "DeFi protocol vs token", it would
         drop to ~0.5 here.
Check 2  Age shortcut: does the model score newer ordinary contracts higher? AUC of
         2023 vs 2022 ordinary Ethereum contracts (and BSC by year). ~0.5 = no drift.
Check 3  Same project hacked twice: test hacks whose code is similar (Jaccard >= 0.5)
         to any training hack are removed, then the test is repeated.
Check 4  Pipeline sanity: the model is retrained with SHUFFLED training labels
         (10 times). Its test AUC must be ~0.5; otherwise something leaks.
Check 5  Stability: the random half-split of ordinary contracts is redrawn 10 times.
Ablation Feature groups are removed one at a time (and kept alone) to show what the
         model relies on. Size-matched and DeFi-matched AUC are reported.

Output: data/results/method_checks.csv, method_ablation.csv,
        data/figures/fig9_ablation.png/.pdf
Run steps 18 and 19 first.
"""
import csv
from collections import defaultdict

import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

import config
import textnorm as tn
from step14_exploit_analysis import INK, MUTED, GRID, load_corpus, save, style
from step15_trivial_baselines import size_and_defi
from step16_robustness_bsc import matched_per_hack
from step17_labels_sensitivity import build_models, cb_scores_for, rf_scores_for
from step19_defi_model import FEATS, TRAIN_END, K_NEG, incident_boot, key, load_features, nearest_by_size

C_BEST = 0.01
GROUPS = {
    "callbacks": ["n_callback"],
    "price reads": ["n_price_read", "open_price_read"],
    "payouts / own balance": ["n_pays_out", "open_pays_out", "n_self_balance"],
    "mint / privileged writes": ["n_mint_burn", "n_sets_priv"],
    "share & division maths": ["n_share_math", "n_division"],
    "signatures": ["n_signature", "n_nonce"],
    "swaps / fees": ["n_swap_lp", "open_swap_lp", "n_fee_logic"],
    "low-level calls": ["n_low_call"],
    "risky combinations": ["R_price_payout", "R_open_call", "R_open_mint", "R_share_payout", "R_sig_no_nonce",
                           "R_callback_pay", "R_balance_accounting", "R_fee_pair", "risk_total"],
    "structure & guards": ["n_functions", "n_external", "n_open", "open_share", "n_guard_modifiers",
                           "n_reentrancy_guard", "n_loop"],
}


def mat(rows, F, feats):
    X = np.array([[F[key(r)][c] for c in feats] for r in rows], dtype=float)
    return np.log1p(np.clip(X, 0, None))


def train_lr(train_h, negs, F, feats, shuffle_rng=None):
    rows = train_h + negs
    y = np.array([1] * len(train_h) + [0] * len(negs))
    if shuffle_rng is not None:
        y = shuffle_rng.permutation(y)
    m = make_pipeline(StandardScaler(), LogisticRegression(C=C_BEST, max_iter=5000, class_weight="balanced"))
    m.fit(mat(rows, F, feats), y)
    return m


def score_dict(model, rows, F, feats):
    return dict(zip(map(key, rows), model.predict_proba(mat(rows, F, feats))[:, 1]))


def matched_2d(hacks, pool, score, k=50):
    """Percentile of each hack among the k pool contracts of its chain closest in log size AND log DeFi words."""
    per = []
    by = defaultdict(list)
    for r in pool:
        by[r["chain"]].append(r)
    for c, cand in by.items():
        A = np.column_stack([np.log1p([r["size"] for r in cand]), np.log1p([r["defi"] for r in cand])])
        mu, sd = A.mean(0), A.std(0) + 1e-9
        Z = (A - mu) / sd
        sc = np.array([score(r) for r in cand])
        for h in hacks:
            if h["chain"] != c:
                continue
            z = (np.array([np.log1p(h["size"]), np.log1p(h["defi"])]) - mu) / sd
            m = sc[np.argsort(((Z - z) ** 2).sum(1))[:k]]
            s = score(h)
            per.append(((np.sum(m < s) + 0.5 * np.sum(m == s)) / len(m), h["incident"]))
    return per


def evaluate(name, s, test_h, pool, rng, out, label=""):
    f = lambda r: s[key(r)]
    res = {}
    for how, fn in (("size-matched", lambda: matched_per_hack(test_h, pool, f, "nn50")),
                    ("size+DeFi-matched", lambda: matched_2d(test_h, pool, f))):
        a, lo, hi, _ = incident_boot(fn(), rng)
        res[how] = (a, lo, hi)
        out.append({"check": label, "method": name, "matching": how, "auc": round(a, 4), "lo": round(lo, 4),
                    "hi": round(hi, 4), "n_test_hacks": len(test_h)})
    print(f"  {name:28s} size-matched {res['size-matched'][0]:.3f} [{res['size-matched'][1]:.3f}-"
          f"{res['size-matched'][2]:.3f}]   size+DeFi-matched {res['size+DeFi-matched'][0]:.3f} "
          f"[{res['size+DeFi-matched'][1]:.3f}-{res['size+DeFi-matched'][2]:.3f}]")
    return res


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
            r["incident"], r["date"] = t["incident"] or r["address"], t["date"]
            hacks.append(r)
    train_h = [r for r in hacks if r["date"] <= TRAIN_END]
    test_h = [r for r in hacks if r["date"] > TRAIN_END]
    ordinary = [r for r in rows if r["split"] in ("eth_test_time", "bsc_test") and key(r) in F]

    def split_pool(seed_rng):
        half = seed_rng.random(len(ordinary)) < 0.5
        return [r for r, h in zip(ordinary, half) if h], [r for r, h in zip(ordinary, half) if not h]

    pool_train, pool_eval = split_pool(np.random.default_rng(config.RANDOM_SEED))   # same split as step 19
    negs = nearest_by_size(train_h, pool_train, K_NEG)
    model = train_lr(train_h, negs, F, FEATS)
    ours = score_dict(model, test_h + pool_eval + ordinary, F, FEATS)
    out = []

    # ---- Check 1: DeFi-protocol shortcut
    print(f"\nCHECK 1 - Compare with contracts of the same size AND same amount of DeFi code "
          f"({len(test_h)} test hacks, {len(pool_eval):,} evaluation contracts):")
    others = {"DeFi words": {key(r): r["defi"] for r in test_h + pool_eval},
              "Size (tokens)": {key(r): r["size"] for r in test_h + pool_eval},
              "Slither (main-4)": {key(r): r["main4"] for r in test_h + pool_eval}}
    st, by, oth, X = build_models(rows)
    if sum(r["strict"] for r in by["eth_train"]) >= 30:
        others["Random Forest (strict)"] = rf_scores_for(st, by, oth, "strict", 1)[0]
    others["Random Forest (main-4)"] = rf_scores_for(st, by, oth, "main4", 1)[0]
    if X is not None:
        others["CodeBERT (main-4)"] = cb_scores_for(rows, X, "main4")
    main_res = evaluate("DeFi-LR (ours)", ours, test_h, pool_eval, rng, out, "check1")
    for n, s in others.items():
        evaluate(n, s, test_h, pool_eval, rng, out, "check1")

    # ---- Check 2: age drift among ordinary contracts
    print("\nCHECK 2 - Does the model score newer ordinary contracts higher? (AUC newer vs older; 0.5 = no drift)")
    for chain in ("ethereum", "bsc"):
        g = [r for r in ordinary if r["chain"] == chain and r["year"]]
        years = sorted({r["year"] for r in g})
        counts = {y: sum(r["year"] == y for r in g) for y in years}
        ys = [y for y in years if counts[y] >= 200]
        for a, b in zip(ys, ys[1:]):
            sub = [r for r in g if r["year"] in (a, b)]
            auc = roc_auc_score([r["year"] == b for r in sub], [ours[key(r)] for r in sub])
            print(f"  {chain:9s} {b} ({counts[b]:,}) vs {a} ({counts[a]:,}):  AUC {auc:.3f}")
            out.append({"check": "check2", "method": f"{chain} {b} vs {a}", "matching": "none", "auc": round(auc, 4)})
    te_s = [ours[key(r)] for r in test_h]
    print(f"  median score: training hacks (scored after training) {np.median(model.predict_proba(mat(train_h, F, FEATS))[:, 1]):.3f}, "
          f"test hacks {np.median(te_s):.3f}, ordinary {np.median([ours[key(r)] for r in pool_eval]):.3f}")

    # ---- Check 3: near-copies between training and test hacks
    perms = tn.make_perms(config.MINHASH_PERMUTATIONS, config.RANDOM_SEED)
    sig = lambda code: tn.minhash(tn.shingle_hashes(tn.abstract_tokens(tn.tokens(code)), config.SHINGLE_SIZE), perms)
    T = np.array([sig(r["code"]) for r in train_h])
    sim = {key(r): float((T == sig(r["code"])).mean(axis=1).max()) for r in test_h}
    for thr in (0.5, 0.3):
        kept = [r for r in test_h if sim[key(r)] < thr]
        print(f"\nCHECK 3 - Test hacks with similarity < {thr} to every training hack: {len(kept)} of {len(test_h)} kept")
        evaluate("DeFi-LR (ours)", ours, kept, pool_eval, rng, out, f"check3_sim<{thr}")
        evaluate("DeFi words", others["DeFi words"], kept, pool_eval, rng, out, f"check3_sim<{thr}")

    # ---- Check 4: shuffled labels
    print("\nCHECK 4 - Model retrained with SHUFFLED labels (should be ~0.5):")
    vals = []
    for i in range(10):
        m = train_lr(train_h, negs, F, FEATS, shuffle_rng=np.random.default_rng(100 + i))
        s = score_dict(m, test_h + pool_eval, F, FEATS)
        vals.append(np.mean([v for v, _ in matched_per_hack(test_h, pool_eval, lambda r: s[key(r)], "nn50")]))
    print(f"  size-matched AUC over 10 shuffles: mean {np.mean(vals):.3f}, min {np.min(vals):.3f}, max {np.max(vals):.3f}")
    out.append({"check": "check4", "method": "shuffled labels", "matching": "size-matched", "auc": round(np.mean(vals), 4),
                "lo": round(np.min(vals), 4), "hi": round(np.max(vals), 4)})

    # ---- Check 5: stability over random splits
    print("\nCHECK 5 - Redraw the random half-split of ordinary contracts 10 times:")
    vs, vd = [], []
    for i in range(10):
        pt, pe = split_pool(np.random.default_rng(1000 + i))
        m = train_lr(train_h, nearest_by_size(train_h, pt, K_NEG), F, FEATS)
        s = score_dict(m, test_h + pe, F, FEATS)
        vs.append(np.mean([v for v, _ in matched_per_hack(test_h, pe, lambda r: s[key(r)], "nn50")]))
        vd.append(np.mean([v for v, _ in matched_2d(test_h, pe, lambda r: s[key(r)])]))
    print(f"  size-matched {np.mean(vs):.3f} ± {np.std(vs):.3f}   size+DeFi-matched {np.mean(vd):.3f} ± {np.std(vd):.3f}")
    out.append({"check": "check5", "method": "DeFi-LR, 10 splits", "matching": "size-matched", "auc": round(np.mean(vs), 4),
                "lo": round(np.min(vs), 4), "hi": round(np.max(vs), 4)})
    out.append({"check": "check5", "method": "DeFi-LR, 10 splits", "matching": "size+DeFi-matched",
                "auc": round(np.mean(vd), 4), "lo": round(np.min(vd), 4), "hi": round(np.max(vd), 4)})

    with (config.DATA / "results" / "method_checks.csv").open("w", newline="") as fh:
        wr = csv.DictWriter(fh, fieldnames=["check", "method", "matching", "auc", "lo", "hi", "n_test_hacks"])
        wr.writeheader()
        wr.writerows(out)

    # ---- Ablation
    print("\nABLATION - remove one feature group (or keep only that group):")
    print(f"  {'group':26s} {'#':>3s} {'without: size / size+DeFi':>28s} {'only: size / size+DeFi':>26s}")
    abl = []
    full = (main_res["size-matched"][0], main_res["size+DeFi-matched"][0])
    print(f"  {'ALL FEATURES':26s} {len(FEATS):3d} {full[0]:13.3f} / {full[1]:.3f}")
    for gname, cols in GROUPS.items():
        cols = [c for c in cols if c in FEATS]
        res = {}
        for mode, feats in (("without", [c for c in FEATS if c not in cols]), ("only", cols)):
            m = train_lr(train_h, negs, F, feats)
            s = score_dict(m, test_h + pool_eval, F, feats)
            f = lambda r: s[key(r)]
            res[mode] = (np.mean([v for v, _ in matched_per_hack(test_h, pool_eval, f, "nn50")]),
                         np.mean([v for v, _ in matched_2d(test_h, pool_eval, f)]))
        print(f"  {gname:26s} {len(cols):3d} {res['without'][0]:13.3f} / {res['without'][1]:.3f} "
              f"{res['only'][0]:13.3f} / {res['only'][1]:.3f}")
        abl.append({"group": gname, "n_features": len(cols),
                    "without_size": round(res["without"][0], 4), "without_size_defi": round(res["without"][1], 4),
                    "only_size": round(res["only"][0], 4), "only_size_defi": round(res["only"][1], 4),
                    "full_size": round(full[0], 4), "full_size_defi": round(full[1], 4)})
    with (config.DATA / "results" / "method_ablation.csv").open("w", newline="") as fh:
        wr = csv.DictWriter(fh, fieldnames=list(abl[0]))
        wr.writeheader()
        wr.writerows(abl)

    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
        plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 9})
        print("\nFigures:")
        fig9(plt, abl, full)
    except ImportError:
        print("matplotlib not installed: figure skipped")
    print("\nSaved data/results/method_checks.csv and method_ablation.csv")


def fig9(plt, abl, full):
    rows = sorted(abl, key=lambda r: r["without_size"])
    fig, ax = plt.subplots(figsize=(6.8, 0.42 * len(rows) + 1.4))
    style(ax)
    ax.grid(axis="y", visible=False)
    ax.grid(axis="x", color=GRID, linewidth=0.8)
    y = np.arange(len(rows))
    ax.axvline(full[0], color="#eb6834", linewidth=1.2, label=f"all features ({full[0]:.2f})")
    ax.axvline(0.5, color=MUTED, linestyle=(0, (4, 3)), linewidth=1)
    for i, r in enumerate(rows):
        ax.plot([r["without_size"], full[0]], [i, i], color=GRID, linewidth=2, zorder=1)
    ax.scatter([r["without_size"] for r in rows], y, marker="o", s=40, color="#2a78d6", edgecolor="white",
               zorder=3, label="model WITHOUT this group")
    ax.scatter([r["only_size"] for r in rows], y, marker="D", s=34, color="#7a7a74", edgecolor="white",
               zorder=3, label="model with ONLY this group")
    ax.set_yticks(y, [f"{r['group']} ({r['n_features']})" for r in rows])
    ax.set_xlabel("ROC-AUC on 2025-2026 hacks, size-matched", color=INK)
    ax.legend(frameon=False, fontsize=7.5, loc="lower center", bbox_to_anchor=(0.5, 1.0), ncol=3)
    save(fig, "fig9_ablation")
    plt.close(fig)


if __name__ == "__main__":
    main()
