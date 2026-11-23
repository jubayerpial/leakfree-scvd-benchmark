"""
Step 16 - Robustness checks and "why does BSC score higher?"

Part 1  Stricter size matching for the real-hack test (step 15 used size deciles).
        Each hacked contract is compared only with ordinary contracts of the same chain
        whose size is closest to it: 10 bins, 50 bins, and the 50 nearest by size.
        If matching works, SIZE itself should drop to ~0.50.

Part 2  Clean real-hack AUCs for Figure 1: the 15 hacks that are near-copies of training
        contracts and the 3 non-contract incidents (step 14) are removed.
        Random Forest: 5 seeds. CodeBERT: 95% bootstrap CI. Figure 1 is redrawn.

Part 3  Why the models score higher on BSC than on Ethereum although they were trained on
        Ethereum only. For every test contract we measure how similar it is to its closest
        training contract (MinHash Jaccard, same method as deduplication). Then:
          - AUC per similarity band, per chain
          - BSC AUC re-weighted so that BSC has the same similarity mix as Ethereum
          - the same re-weighting by size and by label rate
        If the BSC advantage disappears after re-weighting, it comes from BSC contracts being
        closer to the training code (template tokens), not from the model generalising better.
        Figure 3 = AUC by similarity band.

Output: data/results/size_matching.csv, hacks_clean.csv, bsc_explained.csv,
        data/figures/fig1_headline (redrawn), fig3_similarity
Run steps 14 and 15 first.
"""
import csv
from collections import defaultdict

import numpy as np
from sklearn.metrics import roc_auc_score

import config
import textnorm as tn
from step14_exploit_analysis import (COLORS, INK, MARKERS, MUTED, codebert_scores, fig1_headline,
                                     load_corpus, save, style)
from step15_trivial_baselines import boot_ci, size_and_defi

SEEDS = 5
N_BOOT = 1000
BANDS = [(0.0, 0.3, "< 0.3"), (0.3, 0.5, "0.3-0.5"), (0.5, 0.7, "0.5-0.7"), (0.7, 0.9, "0.7-0.9")]


# ---------------------------------------------------------------------------------
def rf_seed_scores(rows):
    from step11_random_forest import Setting
    for r in rows:
        r["y"] = r["main4"]
    by = defaultdict(list)
    for r in rows:
        by[r["split"]].append(r)
    others = [by["eth_test_time"], by["bsc_test"], by["exploit"]]
    print(f"Random Forest: building features, then {SEEDS} seeds (a few minutes)...")
    st = Setting(by["eth_train"], by["eth_val"], others)
    out = []
    for seed in range(SEEDS):
        score, _ = st.fit(seed)
        d = {}
        for g in others:
            for r, s in zip(g, score(g)):
                d[(r["split"], r["chain"], r["address"])] = float(s)
        out.append(d)
        print(f"  seed {seed} done")
    return out


def key(r):
    return (r["split"], r["chain"], r["address"])


# ---- Part 1 ------------------------------------------------------------------------
def matched_per_hack(hacks, ordinary, score, how):
    """List of (percentile of hack among its matched ordinary contracts, incident)."""
    per = []
    by_chain = defaultdict(list)
    for r in ordinary:
        by_chain[r["chain"]].append(r)
    for c, pool in by_chain.items():
        logsize = np.log1p(np.array([r["size"] for r in pool]))
        sc = np.array([score(r) for r in pool])
        if how.startswith("bins"):
            nb = int(how[4:])
            edges = np.quantile(logsize, np.linspace(0, 1, nb + 1)[1:-1])
            pbin = np.searchsorted(edges, logsize, "right")
        for h in hacks:
            if h["chain"] != c:
                continue
            hs = np.log1p(h["size"])
            if how.startswith("bins"):
                m = sc[pbin == np.searchsorted(edges, hs, "right")]
            else:                                   # "nn50": the 50 closest in size
                m = sc[np.argsort(np.abs(logsize - hs))[:50]]
            if len(m) == 0:
                continue
            s = score(h)
            per.append(((np.sum(m < s) + 0.5 * np.sum(m == s)) / len(m), h["incident"] or h["address"]))
    return per


# ---- Part 3 ------------------------------------------------------------------------
def similarity_to_training(rows, test):
    perms = tn.make_perms(config.MINHASH_PERMUTATIONS, config.RANDOM_SEED)

    def sig(code):
        return tn.minhash(tn.shingle_hashes(tn.abstract_tokens(tn.tokens(code)), config.SHINGLE_SIZE), perms)

    train = [r for r in rows if r["split"] in ("eth_train", "eth_val")]
    print(f"Similarity: {len(test)} test contracts vs {len(train)} training contracts (a few minutes)...")
    T = np.array([sig(r["code"]) for r in train])
    for i, r in enumerate(test):
        r["sim"] = float((T == sig(r["code"])).mean(axis=1).max())
        if (i + 1) % 2000 == 0:
            print(f"  {i + 1:,} / {len(test):,}")


def band_of(s):
    for i, (lo, hi, _) in enumerate(BANDS):
        if lo <= s < hi:
            return i
    return len(BANDS) - 1


def reweighted_auc(target, source, score, feature, nbins=None):
    """AUC on `target` with weights that give it the same distribution of `feature` as `source`."""
    if nbins:
        edges = np.quantile([feature(r) for r in source], np.linspace(0, 1, nbins + 1)[1:-1])
        b = lambda r: int(np.searchsorted(edges, feature(r), "right"))
    else:
        b = feature
    ps, pt = defaultdict(float), defaultdict(float)
    for r in source:
        ps[b(r)] += 1 / len(source)
    for r in target:
        pt[b(r)] += 1 / len(target)
    w = np.array([ps[b(r)] / pt[b(r)] for r in target])
    y = [r["main4"] for r in target]
    return roc_auc_score(y, [score(r) for r in target], sample_weight=w)


# ---------------------------------------------------------------------------------
def main():
    path = config.DATA / "exploit_types.csv"
    if not path.exists():
        raise SystemExit("Run step 14 first.")
    types = {(r["chain"], r["address"]): r for r in csv.DictReader(path.open())}

    rows = load_corpus()
    size_and_defi(rows)
    ordinary = [r for r in rows if r["split"] in ("eth_test_time", "bsc_test")]
    hacks = []
    for r in rows:
        t = types.get((r["chain"], r["address"])) if r["split"] == "exploit" else None
        if t and t["type"] != "EXCLUDE" and t.get("seen_in_training") != "1":
            r["incident"] = t["incident"]
            hacks.append(r)
    print(f"{len(hacks)} clean hacked contracts, {len(ordinary)} ordinary contracts")

    rf = rf_seed_scores(rows)
    cb = codebert_scores(rows)
    scores = {"Size (tokens)": lambda r: r["size"], "DeFi words": lambda r: r["defi"],
              "Slither": lambda r: r["main4"], "Random Forest": lambda r: rf[0][key(r)]}
    if cb:
        scores["CodeBERT"] = lambda r: cb[key(r)]
    rng = np.random.default_rng(config.RANDOM_SEED)
    results = config.DATA / "results"
    results.mkdir(exist_ok=True)

    # ---- Part 1
    print("\nPART 1 - Real hacks, AUC with stricter size matching [95% CI]:")
    hows = [("bins10", "10 size bins"), ("bins50", "50 size bins"), ("nn50", "50 nearest by size")]
    print(f"  {'score':16s}" + "".join(f"{h[1]:>26s}" for h in hows))
    out1 = []
    for n, f in scores.items():
        line = f"  {n:16s}"
        for how, label in hows:
            a, lo, hi = boot_ci(matched_per_hack(hacks, ordinary, f, how), rng)
            out1.append({"score": n, "matching": label, "auc": round(a, 4), "lo": round(lo, 4), "hi": round(hi, 4)})
            line += f"     {a:.3f} [{lo:.3f}-{hi:.3f}]"
        print(line)
    with (results / "size_matching.csv").open("w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=list(out1[0]))
        w.writeheader()
        w.writerows(out1)

    # ---- Part 2
    print("\nPART 2 - Clean real-hack ROC-AUC (hacked vs ordinary of the same chain):")
    out2 = []
    for chain, test in (("ethereum", "HACKS eth"), ("bsc", "HACKS bsc")):
        h = [r for r in hacks if r["chain"] == chain]
        o = [r for r in ordinary if r["chain"] == chain]
        y = [1] * len(h) + [0] * len(o)
        aucs = [roc_auc_score(y, [s[key(r)] for r in h + o]) for s in rf]
        for seed, a in enumerate(aucs):
            out2.append({"model": "Random Forest", "test": test, "seed": seed, "roc_auc": round(a, 4),
                         "auc_lo": "", "auc_hi": "", "n_hacks": len(h)})
        line = f"  {chain:9s} n={len(h):3d}   RF {np.mean(aucs):.3f} ± {np.std(aucs):.3f}"
        if cb:
            a = roc_auc_score(y, [cb[key(r)] for r in h + o])
            inc = defaultdict(list)
            for r in h:
                inc[r["incident"] or r["address"]].append(cb[key(r)])
            groups = list(inc.values())
            os_ = np.array([cb[key(r)] for r in o])
            boots = []
            for _ in range(N_BOOT):
                hs = [v for i in rng.integers(0, len(groups), len(groups)) for v in groups[i]]
                ob = os_[rng.integers(0, len(os_), len(os_))]
                boots.append(roc_auc_score([1] * len(hs) + [0] * len(ob), np.concatenate([hs, ob])))
            lo, hi = np.percentile(boots, [2.5, 97.5])
            out2.append({"model": "CodeBERT", "test": test, "seed": "", "roc_auc": round(a, 4),
                         "auc_lo": round(lo, 4), "auc_hi": round(hi, 4), "n_hacks": len(h)})
            line += f"   CodeBERT {a:.3f} [{lo:.3f}-{hi:.3f}]"
        print(line)
    with (results / "hacks_clean.csv").open("w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=list(out2[0]))
        w.writeheader()
        w.writerows(out2)

    # ---- Part 3
    print("\nPART 3 - Why is BSC easier?")
    similarity_to_training(rows, ordinary)
    eth = [r for r in ordinary if r["chain"] == "ethereum"]
    bsc = [r for r in ordinary if r["chain"] == "bsc"]
    models = {"Random Forest": lambda r: rf[0][key(r)]}
    if cb:
        models["CodeBERT"] = lambda r: cb[key(r)]
    out3 = []

    def describe(name, g):
        sims = np.array([r["sim"] for r in g])
        return (f"  {name:9s} n={len(g):5,}  label rate {np.mean([r['main4'] for r in g]):.2f}  "
                f"median size {np.median([r['size'] for r in g]):,.0f}  "
                f"median similarity to training {np.median(sims):.2f}  "
                f"share >= 0.7: {np.mean(sims >= 0.7):.0%}")
    print(describe("Ethereum", eth))
    print(describe("BSC", bsc))

    print("\n  AUC by similarity to the closest training contract:")
    print(f"  {'band':10s}" + "".join(f"{c + ' ' + m[:8]:>22s}" for c in ("ETH", "BSC") for m in models))
    for i, (_, _, label) in enumerate(BANDS):
        line = f"  {label:10s}"
        for cname, g in (("Ethereum", eth), ("BSC", bsc)):
            sub = [r for r in g if band_of(r["sim"]) == i]
            for m, f in models.items():
                y = [r["main4"] for r in sub]
                a = roc_auc_score(y, [f(r) for r in sub]) if len(set(y)) == 2 and len(sub) >= 30 else float("nan")
                out3.append({"part": "band", "chain": cname, "band": label, "model": m, "n": len(sub),
                             "label_rate": round(np.mean(y), 3) if y else "", "auc": round(a, 4)})
                line += f"{a:>12.3f} (n={len(sub):>5})"
        print(line)

    print("\n  BSC AUC before and after giving BSC Ethereum's mix of ...")
    for m, f in models.items():
        e = roc_auc_score([r["main4"] for r in eth], [f(r) for r in eth])
        b = roc_auc_score([r["main4"] for r in bsc], [f(r) for r in bsc])
        rw_sim = reweighted_auc(bsc, eth, f, lambda r: band_of(r["sim"]))
        rw_size = reweighted_auc(bsc, eth, f, lambda r: np.log1p(r["size"]), nbins=10)
        rw_both = reweighted_auc(bsc, eth, f, lambda r: (band_of(r["sim"]),
                                 int(np.searchsorted(np.quantile([np.log1p(x["size"]) for x in eth], [0.25, 0.5, 0.75]),
                                                     np.log1p(r["size"])))))
        print(f"  {m:14s} ETH {e:.3f} | BSC {b:.3f} -> similarity mix {rw_sim:.3f}, size mix {rw_size:.3f}, "
              f"both {rw_both:.3f}")
        for part, v in (("eth", e), ("bsc", b), ("bsc_reweighted_similarity", rw_sim),
                        ("bsc_reweighted_size", rw_size), ("bsc_reweighted_both", rw_both)):
            out3.append({"part": part, "chain": "", "band": "", "model": m, "n": "", "label_rate": "", "auc": round(v, 4)})
    with (results / "bsc_explained.csv").open("w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=["part", "chain", "band", "model", "n", "label_rate", "auc"])
        w.writeheader()
        w.writerows(out3)

    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
        plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 9})
        print("\nFigures:")
        fig1_headline(plt)
        fig3_similarity(plt, out3, eth, bsc, models)
    except ImportError:
        print("matplotlib not installed: figures skipped")
    print("\nSaved data/results/size_matching.csv, hacks_clean.csv, bsc_explained.csv")


def fig3_similarity(plt, out3, eth, bsc, models):
    fig, (ax, ax2) = plt.subplots(1, 2, figsize=(7.2, 3.2), gridspec_kw={"width_ratios": [1.5, 1]})
    style(ax)
    style(ax2)
    x = np.arange(len(BANDS))
    for cname, ls in (("Ethereum", "-"), ("BSC", (0, (4, 2)))):
        for m in models:
            v = [next((o["auc"] for o in out3 if o["part"] == "band" and o["chain"] == cname
                       and o["model"] == m and o["band"] == b[2]), np.nan) for b in BANDS]
            ax.plot(x, v, linestyle=ls, marker=MARKERS[m], color=COLORS[m], ms=5, linewidth=1.6,
                    markeredgecolor="white", label=f"{m}, {cname}")
    ax.set_xticks(x, [b[2] for b in BANDS])
    ax.set_xlabel("Similarity to closest training contract", color=INK)
    ax.set_ylabel("ROC-AUC (tool labels)", color=INK)
    ax.legend(frameon=False, fontsize=7, loc="lower right")
    # right: how many contracts fall in each band
    w = 0.38
    for off, (cname, g, col) in zip((-w / 2, w / 2), (("Ethereum", eth, "#2a78d6"), ("BSC", bsc, "#9ec5f4"))):
        share = [np.mean([band_of(r["sim"]) == i for r in g]) for i in range(len(BANDS))]
        ax2.bar(x + off, share, width=w, color=col, edgecolor="white", linewidth=1.5, label=cname)
    ax2.set_xticks(x, [b[2] for b in BANDS], fontsize=7)
    ax2.set_ylabel("Share of test contracts", color=INK)
    ax2.set_xlabel("Similarity band", color=INK)
    ax2.yaxis.set_major_formatter(plt.FuncFormatter(lambda v, _: f"{v:.0%}"))
    ax2.legend(frameon=False, fontsize=7)
    fig.tight_layout()
    save(fig, "fig3_similarity")
    plt.close(fig)


if __name__ == "__main__":
    main()
