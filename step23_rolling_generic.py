"""
Step 23 - Rolling-origin evaluation and design-free features (answers two reviewer concerns)

Concern 1, "the test set is small (109 exploits)":
    We repeat the DeFi-LR experiment at three cut-off dates. Each time the model is trained only
    on exploits BEFORE the cut-off and tested on the exploits AFTER it:
        train <= 2022  ->  test 2023
        train <= 2023  ->  test 2024
        train <= 2024  ->  test 2025-26   (the main result of step 19)
    Every exploit from 2023 on is then scored by a model that never saw it or anything later,
    and the pooled test set is about twice as large.

Concern 2, "the hand-made risky combinations were designed after looking at all incidents":
    A second, DESIGN-FREE model uses no hand-picked combinations. For every function it records
    17 basic flags (the step 18 primitives + open/callback/guard/visible) and counts, per contract,
    how many functions have each flag and each PAIR of flags (17 + 136 = 153 counts). An L1
    logistic regression, with its strength chosen by incident-grouped cross-validation on the
    training period only, decides which counts matter. If it matches DeFi-LR, the result does not
    depend on knowledge of the test incidents.

Also written: the attack types of the kept exploits per period (training <= 2024 vs test), which
shows that every attack type the features target already occurs in the training period.

Run:  python step23_rolling_generic.py          (about 10-20 minutes on Colab, CPU)
Needs: data/corpus.jsonl.gz, data/defi_features.csv.gz (step 18), data/exploit_types.csv (step 14)
Writes: data/results/rolling_origin.csv, data/results/attack_types_by_period.csv,
        data/figures/fig10_rolling.png/.pdf
"""
import csv
import re
import warnings
from collections import Counter, defaultdict
from itertools import combinations

import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

import config
import step18_defi_features as s18
from step14_exploit_analysis import load_corpus
from step15_trivial_baselines import size_and_defi
from step16_robustness_bsc import matched_per_hack
from step19_defi_model import K_NEG, grouped_folds, incident_boot, key, load_features, matrix, nearest_by_size

warnings.filterwarnings("ignore", category=FutureWarning)
warnings.filterwarnings("ignore", category=UserWarning)

FOLDS = [("2022-12-31", "2023-12-31", "2023"),
         ("2023-12-31", "2024-12-31", "2024"),
         ("2024-12-31", "9999-12-31", "2025–26")]
MIN_TRAIN = 15                       # skip a fold with fewer training exploits
FLAGS = s18.PRIMS + ["open", "callback", "reentrancy_guard", "visible"]
PAIRS = list(combinations(range(len(FLAGS)), 2))
GEN_COLS = ["f_" + f for f in FLAGS] + [f"p_{FLAGS[i]}__{FLAGS[j]}" for i, j in PAIRS] + ["n_functions"]
METHODS = ["DeFi-LR (ours)", "Design-free LR", "DeFi words", "Size"]


# ---- design-free features --------------------------------------------------------------
def generic_features(code):
    funcs = list(s18.split_functions(code))
    guard_mods = {n for k, n, _, b in funcs if k == "modifier" and s18.MSG_CHECK.search(b)}
    single = np.zeros(len(FLAGS))
    pair = np.zeros(len(PAIRS))
    n_fn = 0
    for kind, name, header, body in funcs:
        if kind != "function":
            continue
        n_fn += 1
        txt = header + " " + body
        visible = bool(re.search(r"\b(external|public)\b", header)) or name in ("receive", "fallback")
        changes = not re.search(r"\b(view|pure)\b", header) and name != "constructor"
        mods_used = set(re.findall(r"\b(\w+)\b", header))
        guarded = (bool(s18.GUARD_MOD.search(header)) or bool(mods_used & guard_mods)
                   or bool(s18.MSG_CHECK.search(body)))
        v = {
            "price_read": bool(s18.PRICE.search(body)),
            "self_balance": bool(s18.SELF_BAL.search(body)),
            "pays_out": bool(s18.PAYS.search(body)),
            "low_call": bool(s18.LOWCALL.search(body)),
            "mint_burn": bool(s18.MINTBURN.search(body)),
            "share_math": bool(s18.SHARE.search(body)) and bool(s18.DIV.search(body) or " * " in body),
            "division": bool(s18.DIV.search(body)),
            "swap_lp": bool(s18.SWAP.search(body)),
            "signature": bool(s18.SIG.search(body)),
            "nonce": bool(s18.NONCE.search(txt)),
            "sets_priv": bool(s18.PRIV.search(body)),
            "loop": bool(s18.LOOP.search(body)),
            "fee_logic": bool(s18.FEE.search(txt)) and "transfer" in name.lower(),
            "open": visible and changes and not guarded,
            "callback": bool(s18.CALLBACK.match(name)) and visible,
            "reentrancy_guard": bool(s18.REENT_MOD.search(header)),
            "visible": visible,
        }
        b = np.array([v[f] for f in FLAGS], dtype=float)
        single += b
        pair += np.array([b[i] * b[j] for i, j in PAIRS])
    return np.log1p(np.concatenate([single, pair, [n_fn]]))


# ---- models ------------------------------------------------------------------------------
def fit_with_cv(X, y, groups, rng, make, grid):
    folds = grouped_folds(groups, 5, rng)
    best_c, best = grid[0], -1.0
    for C in grid:
        aucs = []
        for k in range(5):
            tr, te = folds != k, folds == k
            if len(set(y[te])) < 2 or len(set(y[tr])) < 2:
                continue
            m = make(C).fit(X[tr], y[tr])
            aucs.append(roc_auc_score(y[te], m.predict_proba(X[te])[:, 1]))
        if aucs and np.mean(aucs) > best:
            best_c, best = C, float(np.mean(aucs))
    return make(best_c).fit(X, y), best_c


def lr_l2(C):
    return make_pipeline(StandardScaler(), LogisticRegression(C=C, max_iter=5000, class_weight="balanced"))


def lr_l1(C):
    return make_pipeline(StandardScaler(), LogisticRegression(C=C, penalty="l1", solver="liblinear",
                                                              max_iter=5000, class_weight="balanced"))


# ---- main --------------------------------------------------------------------------------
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
    ordinary = [r for r in rows if r["split"] in ("eth_test_time", "bsc_test") and key(r) in F]
    half = rng.random(len(ordinary)) < 0.5                   # the same halves as step 19
    state = rng.bit_generator.state                         # step 19's random state at this point

    def fresh():                                            # each fold's cross-validation starts here,
        g = np.random.default_rng()                         # so the 2025-26 fold repeats step 19 exactly
        g.bit_generator.state = state
        return g
    boot = np.random.default_rng(config.RANDOM_SEED + 1)    # for confidence intervals only
    pool_train = [r for r, h in zip(ordinary, half) if h]
    pool_eval = [r for r, h in zip(ordinary, half) if not h]
    print(f"Exploits kept: {len(hacks)}; ordinary contracts: {len(ordinary):,} "
          f"({len(pool_train):,} for training negatives, {len(pool_eval):,} for testing)")

    # attack types per period (feature provenance)
    out_dir = config.DATA / "results"
    out_dir.mkdir(exist_ok=True)
    cnt = defaultdict(Counter)
    for h in hacks:
        cnt[h["atype"]]["train_upto_2024" if h["date"] <= "2024-12-31" else "test_2025_26"] += 1
    with (out_dir / "attack_types_by_period.csv").open("w", newline="") as fh:
        w = csv.writer(fh)
        w.writerow(["attack_type", "train_upto_2024", "test_2025_26"])
        for t, c in sorted(cnt.items(), key=lambda x: -sum(x[1].values())):
            w.writerow([t, c["train_upto_2024"], c["test_2025_26"]])
    print("\nAttack types of the kept exploits (training period <= 2024 | test 2025-26):")
    for t, c in sorted(cnt.items(), key=lambda x: -sum(x[1].values())):
        print(f"  {t:42s} {c['train_upto_2024']:4d} | {c['test_2025_26']:4d}")

    # design-free features for every contract that can be used
    print("\nComputing design-free features...")
    need = hacks + ordinary
    G = {}
    for i, r in enumerate(need):
        G[key(r)] = generic_features(r["code"])
        if (i + 1) % 3000 == 0:
            print(f"  {i + 1:,} / {len(need):,}")

    per_all = {m: [] for m in METHODS}
    results = []
    for cut, end, label in FOLDS:
        train_h = [h for h in hacks if h["date"] <= cut]
        test_h = [h for h in hacks if cut < h["date"] <= end]
        if len(train_h) < MIN_TRAIN or not test_h:
            print(f"\nFold test {label}: skipped ({len(train_h)} training exploits, {len(test_h)} test exploits)")
            continue
        negs = nearest_by_size(train_h, pool_train, K_NEG)
        tr = train_h + negs
        y = np.array([1] * len(train_h) + [0] * len(negs))
        groups = [r["incident"] if i < len(train_h) else "neg_" + r["address"] for i, r in enumerate(tr)]
        ev = test_h + pool_eval

        hand, c_hand = fit_with_cv(matrix(tr, F), y, groups, fresh(), lr_l2, (0.01, 0.1, 1.0))
        Xg = np.array([G[key(r)] for r in tr])
        gen, c_gen = fit_with_cv(Xg, y, groups, fresh(), lr_l1, (0.003, 0.01, 0.03, 0.1, 0.3, 1.0))
        s_hand = dict(zip(map(key, ev), hand.predict_proba(matrix(ev, F))[:, 1]))
        s_gen = dict(zip(map(key, ev), gen.predict_proba(np.array([G[key(r)] for r in ev]))[:, 1]))
        n_used = int(np.sum(np.abs(gen[-1].coef_) > 1e-9))
        scorers = {"DeFi-LR (ours)": lambda r: s_hand[key(r)],
                   "Design-free LR": lambda r: s_gen[key(r)],
                   "DeFi words": lambda r: r["defi"],
                   "Size": lambda r: r["size"]}
        print(f"\nFold test {label}: train {len(train_h)} exploits (+{len(negs):,} ordinary), "
              f"test {len(test_h)} exploits | C hand {c_hand}, C design-free {c_gen} "
              f"({n_used} of {len(GEN_COLS)} counts used)")
        for m in METHODS:
            per = matched_per_hack(test_h, pool_eval, scorers[m], "nn50")
            per_all[m] += per
            a, lo, hi, _ = incident_boot(per, boot)
            results.append([label, m, len(train_h), len(test_h), round(a, 3), round(lo, 3), round(hi, 3), "", ""])
            print(f"  {m:16s} size-matched AUC {a:.3f} [{lo:.3f}-{hi:.3f}]")

    # pooled over all folds, with paired differences
    print("\nPooled over all test years:")
    pooled = {}
    for m in METHODS:
        a, lo, hi, _ = incident_boot(per_all[m], boot)
        pooled[m] = (a, lo, hi)
        n = len(per_all[m])
        results.append(["pooled", m, "", n, round(a, 3), round(lo, 3), round(hi, 3), "", ""])
        print(f"  {m:16s} {a:.3f} [{lo:.3f}-{hi:.3f}]  (n = {n})")
    for a_m, b_m in (("DeFi-LR (ours)", "DeFi words"), ("Design-free LR", "DeFi words"),
                     ("DeFi-LR (ours)", "Design-free LR"), ("DeFi-LR (ours)", "Size")):
        d, lo, hi, p = incident_boot(per_all[a_m], boot, paired=per_all[b_m])
        results.append(["pooled", f"{a_m} minus {b_m}", "", len(per_all[a_m]), round(d, 3), round(lo, 3),
                        round(hi, 3), f"{p:.4f}", "paired"])
        print(f"  {a_m} minus {b_m}: {d:+.3f} [{lo:+.3f}, {hi:+.3f}], p = {p:.4f}")

    with (out_dir / "rolling_origin.csv").open("w", newline="") as fh:
        w = csv.writer(fh)
        w.writerow(["test_period", "method", "train_exploits", "test_exploits", "auc_size_matched",
                    "lo", "hi", "p", "note"])
        w.writerows(results)
    print(f"\nSaved {out_dir / 'rolling_origin.csv'} and attack_types_by_period.csv")
    figure(results)


def figure(results):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    plt.rcParams.update({"font.family": "DejaVu Sans", "pdf.fonttype": 42, "font.size": 8})
    colors = {"DeFi-LR (ours)": "#e8672f", "Design-free LR": "#8f3a12", "DeFi words": "#7a7974", "Size": "#b9b7b0"}
    periods = [r[0] for r in results if r[1] == "Size"]
    fig, ax = plt.subplots(figsize=(6.6, 3.0))
    off = {m: (i - 1.5) * 0.17 for i, m in enumerate(METHODS)}
    for m in METHODS:
        pts = [r for r in results if r[1] == m]
        x = np.array([periods.index(r[0]) for r in pts]) + off[m]
        yv = np.array([r[4] for r in pts])
        err = np.array([[r[4] - r[5] for r in pts], [r[6] - r[4] for r in pts]])
        ax.errorbar(x, yv, yerr=err, fmt="o", ms=5, capsize=2.5, lw=1.2, color=colors[m], label=m,
                    mec="white", mew=0.8)
    ax.axhline(0.5, color="#5f5e58", lw=0.8, ls="--")
    ax.text(len(periods) - 0.5, 0.505, "chance", ha="right", va="bottom", fontsize=7, color="#5f5e58")
    labels = []
    for p in periods:
        n = next(r[3] for r in results if r[0] == p and r[1] == "Size")
        labels.append(f"{'All years pooled' if p == 'pooled' else 'Test ' + p}\n({n} exploits)")
    ax.set_xticks(range(len(periods)), labels)
    ax.set_ylabel("Size-matched ROC-AUC")
    ax.set_ylim(0.3, 0.95)
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)
    ax.grid(axis="y", color="#e8e6e0", lw=0.6)
    ax.set_axisbelow(True)
    ax.legend(frameon=False, ncol=4, loc="upper center", bbox_to_anchor=(0.5, 1.16), fontsize=7.5)
    fig.tight_layout()
    out = config.DATA / "figures"
    out.mkdir(exist_ok=True)
    fig.savefig(out / "fig10_rolling.png", dpi=300, bbox_inches="tight")
    fig.savefig(out / "fig10_rolling.pdf", bbox_inches="tight")
    print(f"Saved {out / 'fig10_rolling.png'}")


if __name__ == "__main__":
    main()
