"""
Step 28 - Era-matched evaluation on both chains (the clean test after steps 25 and 27)

Steps 25 and 27 showed that DeFi-LR's advantage shrinks when the ordinary contracts come from the
same years as the exploits: a model learns the era of whatever ordinary contracts it is trained
on. This step runs the clean version on BOTH chains, with all 2025-26 exploits:
  training: exploits up to 2024 + size-matched ordinary contracts DEPLOYED IN 2024 (same chain)
  testing:  exploits from 2025-26 vs ordinary contracts DEPLOYED IN 2025-26 (same chain)
Recent ordinary contracts come from step 24 (run it for ethereum and bsc); 2024 contracts are
used only for training and 2025-26 contracts only for testing.

Compared: DeFi-LR (era-matched), design-free LR (era-matched), DeFi-LR trained as in the paper
(old negatives), DeFi words, size. Paired incident-level bootstrap for the differences. The share
of exploits caught in the top 20% of same-era ordinary contracts is also reported.

Run:  python step28_era_matched.py      (about 5 minutes; redoes the duplicate check when step 24
                                         has collected new contracts since the last run)
Also compares the number of Semgrep findings (step 26's scan; needs semgrep + the rules folder).
Writes: data/results/era_matched.csv, data/figures/fig11_era.png/.pdf
"""
import csv

import numpy as np

import config
import step18_defi_features as s18
from step14_exploit_analysis import load_corpus
from step15_trivial_baselines import size_and_defi
from step16_robustness_bsc import matched_per_hack
from step19_defi_model import K_NEG, incident_boot, key, load_features, matrix, nearest_by_size
from step23_rolling_generic import fit_with_cv, generic_features, lr_l1, lr_l2
from step25_recent_test import KEPT, dedup_recent, load_kept, load_recent

METHODS = ["DeFi-LR (era-matched)", "Design-free LR (era-matched)", "DeFi-LR (paper training)", "DeFi words", "Size"]


SEMGREP = "Semgrep findings"


def semgrep_counts(rows):
    """Number of Semgrep (Decurity) findings per contract, from step 26's per-file scan cache.
    Recent contracts not yet scanned are scanned now. Skipped if Semgrep or its rules are missing."""
    import step26_second_tool as s26
    if not s26.FILECACHE.exists():
        print("Semgrep comparison skipped: run step 26 first")
        return None
    try:
        found, _ = s26.load_or_scan(rows, False, limit=1, fetch=False)   # limit: do not rewrite step 26's file
    except SystemExit as e:
        print(f"Semgrep comparison skipped: {e}")
        return None
    return {k: len(v) for k, v in found.items()}


def recent_contracts(rows, types):
    idx = [config.DATA / "recent" / f"{c}_index.csv" for c in config.CHAIN_IDS]
    newest = max((p.stat().st_mtime for p in idx if p.exists()), default=0)
    if KEPT.exists() and KEPT.stat().st_mtime >= newest:
        print("Using the de-duplicated recent contracts saved earlier (data/recent/kept.csv)")
        return load_kept()
    print("New contracts since the last duplicate check: checking again (about 15 minutes)")
    return dedup_recent(rows, types, load_recent())


def main():
    types = {(r["chain"], r["address"]): r for r in csv.DictReader((config.DATA / "exploit_types.csv").open())}
    F = load_features()
    rows = load_corpus()
    size_and_defi(rows)
    kept = [r for r in recent_contracts(rows, types) if r["code"]]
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

    boot = np.random.default_rng(config.RANDOM_SEED + 5)
    pool_train = [r for r, h in zip(ordinary, half) if h]
    pool_eval = [r for r, h in zip(ordinary, half) if not h]
    for r in hacks + ordinary:
        if key(r) not in G:
            G[key(r)] = generic_features(r["code"])

    chains = sorted({r["chain"] for r in kept})
    recent24 = [r for r in kept if r["year"] == "2024"]
    recent_test = [r for r in kept if r["year"] >= "2025"]
    train_h = [h for h in hacks if h["date"] <= "2024-12-31" and h["chain"] in chains]
    test_h = [h for h in hacks if h["date"] > "2024-12-31" and h["chain"] in chains]
    print(f"Chains with recent contracts: {', '.join(chains)}")
    for c in chains:
        print(f"  {c}: training {sum(h['chain'] == c for h in train_h)} exploits + "
              f"{sum(r['chain'] == c for r in recent24)} ordinary (2024) | testing "
              f"{sum(h['chain'] == c for h in test_h)} exploits vs {sum(r['chain'] == c for r in recent_test)} "
              f"ordinary (2025-26)")

    def fit(hk, negs):
        tr = hk + negs
        y = np.array([1] * len(hk) + [0] * len(negs))
        groups = [r["incident"] if i < len(hk) else "neg_" + r["address"] for i, r in enumerate(tr)]
        hand, c1 = fit_with_cv(matrix(tr, F), y, groups, fresh(), lr_l2, (0.01, 0.1, 1.0))
        gen, c2 = fit_with_cv(np.array([G[key(r)] for r in tr]), y, groups, fresh(), lr_l1,
                              (0.003, 0.01, 0.03, 0.1, 0.3, 1.0))
        return hand, gen, c1, c2

    era_negs = nearest_by_size(train_h, recent24, K_NEG)
    hand_e, gen_e, c1, c2 = fit(train_h, era_negs)
    all_train = [h for h in hacks if h["date"] <= "2024-12-31"]
    hand_p, _, _, _ = fit(all_train, nearest_by_size(all_train, pool_train, K_NEG))
    print(f"Era-matched training: {len(train_h)} exploits + {len(era_negs)} ordinary (2024); C = {c1} / {c2}")

    ev = test_h + recent_test + pool_eval
    s1 = dict(zip(map(key, ev), hand_e.predict_proba(matrix(ev, F))[:, 1]))
    s2 = dict(zip(map(key, ev), gen_e.predict_proba(np.array([G[key(r)] for r in ev]))[:, 1]))
    s3 = dict(zip(map(key, ev), hand_p.predict_proba(matrix(ev, F))[:, 1]))
    scorers = {METHODS[0]: lambda r: s1[key(r)], METHODS[1]: lambda r: s2[key(r)],
               METHODS[2]: lambda r: s3[key(r)], "DeFi words": lambda r: r["defi"], "Size": lambda r: r["size"]}
    methods = list(METHODS)
    sg = semgrep_counts(ev)
    if sg is not None:
        scorers[SEMGREP] = lambda r: sg.get(key(r), 0)
        methods.append(SEMGREP)

    out, per_all = [], {}
    groups_to_test = [("all chains", test_h)] + ([(c, [h for h in test_h if h["chain"] == c]) for c in chains]
                                                if len(chains) > 1 else [])
    for gname, th in groups_to_test:
        if not th:
            continue
        pool = [r for r in recent_test if r["chain"] in {h["chain"] for h in th}]
        print(f"\n{gname}: {len(th)} exploits (2025-26) vs {len(pool):,} ordinary contracts deployed 2025-26")
        per = {m: matched_per_hack(th, pool, f, "nn50") for m, f in scorers.items()}
        if gname == "all chains":
            per_all = per
        for m in methods:
            a, lo, hi, _ = incident_boot(per[m], boot)
            caught = np.mean([v > 0.8 for v, _ in per[m]])
            out.append([gname, m, len(th), len(pool), round(a, 3), round(lo, 3), round(hi, 3), round(caught, 3), ""])
            print(f"  {m:30s} {a:.3f} [{lo:.3f}-{hi:.3f}]  caught in top 20%: {caught:.0%}")
        pairs = [(METHODS[0], "DeFi words"), (METHODS[0], "Size"), (METHODS[1], "DeFi words"), (METHODS[0], METHODS[2])]
        if SEMGREP in methods:
            pairs.append((METHODS[0], SEMGREP))
        for a_m, b_m in pairs:
            d, lo, hi, p = incident_boot(per[a_m], boot, paired=per[b_m])
            out.append([gname, f"{a_m} minus {b_m}", len(th), len(pool), round(d, 3), round(lo, 3), round(hi, 3),
                        "", f"{p:.4f}"])
            print(f"  {a_m} minus {b_m}: {d:+.3f} [{lo:+.3f}, {hi:+.3f}], p = {p:.4f}")

    # the paper's setting on the same exploits, for comparison: paper training, old ordinary contracts
    print(f"\nSame exploits, paper setting: vs {len(pool_eval):,} ordinary contracts from before mid-2023")
    for m in [METHODS[2], "DeFi words", "Size"] + ([SEMGREP] if SEMGREP in methods else []):
        a, lo, hi, _ = incident_boot(matched_per_hack(test_h, pool_eval, scorers[m], "nn50"), boot)
        out.append(["paper setting (old ordinary)", m, len(test_h), len(pool_eval), round(a, 3), round(lo, 3),
                    round(hi, 3), "", ""])
        print(f"  {m:30s} {a:.3f} [{lo:.3f}-{hi:.3f}]")

    res = config.DATA / "results"
    res.mkdir(exist_ok=True)
    with (res / "era_matched.csv").open("w", newline="") as fh:
        w = csv.writer(fh)
        w.writerow(["exploits", "method", "n_exploits", "n_ordinary", "auc_or_diff", "lo", "hi", "caught_top20", "p"])
        w.writerows(out)
    print(f"\nSaved {res / 'era_matched.csv'}")
    figure(out)


def figure(out):
    """Size-matched AUC on the same 2025-26 exploits: paper setting vs era-matched."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    plt.rcParams.update({"font.family": "DejaVu Sans", "pdf.fonttype": 42, "font.size": 8})
    get = lambda grp, m: next((r for r in out if r[0] == grp and r[1] == m), None)
    labels = ["DeFi-LR", "DeFi words", "Size"]
    old = [get("paper setting (old ordinary)", m) for m in (METHODS[2], "DeFi words", "Size")]
    new = [get("all chains", m) for m in (METHODS[0], "DeFi words", "Size")]
    fig, ax = plt.subplots(figsize=(5.2, 3.0))
    x = np.arange(len(labels))
    top = 0.6
    for vals, dx, col, lab in ((old, -0.14, "#9a9893", "Paper setting: ordinary contracts from before mid-2023"),
                               (new, 0.14, "#e8672f", "Era-matched: trained on 2024, tested on 2025-26 contracts")):
        if any(v is None for v in vals):
            continue
        y = np.array([v[4] for v in vals])
        err = np.array([[v[4] - v[5] for v in vals], [v[6] - v[4] for v in vals]])
        top = max(top, max(v[6] for v in vals))
        ax.errorbar(x + dx, y, yerr=err, fmt="o", ms=5, capsize=2.5, lw=1.2, color=col, label=lab,
                    mec="white", mew=0.8)
    ax.axhline(0.5, color="#5f5e58", lw=0.8, ls="--")
    ax.set_xticks(x, labels)
    ax.set_xlim(-0.5, len(labels) - 0.5)
    ax.set_ylabel("Size-matched ROC-AUC\n(2025-26 exploits)")
    ax.set_ylim(0.4, min(1.02, top + 0.05))
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)
    ax.grid(axis="y", color="#e8e6e0", lw=0.6)
    ax.set_axisbelow(True)
    ax.legend(frameon=False, fontsize=7, loc="upper center", bbox_to_anchor=(0.5, -0.12), ncol=1)
    fig.tight_layout()
    d = config.DATA / "figures"
    d.mkdir(exist_ok=True)
    fig.savefig(d / "fig11_era.png", dpi=300, bbox_inches="tight")
    fig.savefig(d / "fig11_era.pdf", bbox_inches="tight")
    print(f"Saved {d / 'fig11_era.png'}")


if __name__ == "__main__":
    main()
