"""
Step 15 - Do the detectors find bugs, or just big DeFi contracts?

Compares the trained detectors with two baselines that know nothing about bugs:
  SIZE        number of code tokens (comments removed)
  DEFI WORDS  how many times DeFi words appear (swap, getReserves, pair, price, ...)

Two tasks, same scores:
  A. Tool labels  - predict the Slither main-4 label on the Ethereum 2022-23 and BSC test sets
  B. Real hacks   - rank hacked contracts above ordinary contracts of the same chain
                    (hacks excluded or leaked in step 14 are left out)

For real hacks the AUC is computed per hacked contract against the ordinary contracts of
its chain (AUC = mean percentile of the hack among ordinary contracts). The SIZE-MATCHED
AUC compares each hack only with ordinary contracts of similar size (same size decile), so
it shows what a detector knows beyond size. 95% CIs come from resampling incidents.

Output: data/results/trivial_baselines.csv, data/figures/fig6_baselines.png/.pdf
Run step 14 first (it writes data/exploit_types.csv).
"""
import csv
import re
from collections import defaultdict

import numpy as np
from sklearn.metrics import roc_auc_score

import config
import textnorm as tn
from step14_exploit_analysis import (COLORS, INK, MUTED, GRID, MARKERS, codebert_scores, load_corpus,
                                     rf_scores, save, style)

DEFI = re.compile(r"\b(swap\w*|getreserves|reserve\w*|pair\w*|price\w*|oracle\w*|liquidity|router|"
                  r"amount(?:s)?(?:in|out)\w*|flash\w*|borrow\w*|lend\w*|collateral\w*|stake\w*|"
                  r"staking|reward\w*|deposit\w*|withdraw\w*|uniswap\w*|pancake\w*|vault\w*|"
                  r"shares?|totalassets|exchangerate\w*)\b", re.I)
N_BOOT = 1000
EXTRA = {"Size (tokens)": "#7a7a74", "DeFi words": "#a68a2a"}
EXTRA_MARK = {"Size (tokens)": "^", "DeFi words": "v"}


def size_and_defi(rows):
    for r in rows:
        norm = tn.normalise(r["code"])
        r["size"] = norm.count(" ") + 1 if norm else 0
        r["defi"] = len(DEFI.findall(norm))


def matched_auc(hacks, ordinary, score, bins=None):
    """Mean over hacks of P(ordinary score < hack score) (+ half of ties).
    bins: function giving a size bin; then a hack is compared only with ordinary contracts in its bin."""
    pools = defaultdict(list)
    for r in ordinary:
        pools[(r["chain"], bins(r) if bins else 0)].append(score(r))
    pools = {k: np.sort(np.array(v)) for k, v in pools.items()}
    per = []
    for h in hacks:
        pool = pools.get((h["chain"], bins(h) if bins else 0))
        if pool is None or len(pool) == 0:
            continue
        s = score(h)
        lo = np.searchsorted(pool, s, "left")
        hi = np.searchsorted(pool, s, "right")
        per.append(((lo + 0.5 * (hi - lo)) / len(pool), h["incident"] or h["address"]))
    return per


def boot_ci(per, rng):
    by = defaultdict(list)
    for v, inc in per:
        by[inc].append(v)
    groups = list(by.values())
    means = []
    for _ in range(N_BOOT):
        pick = rng.integers(0, len(groups), len(groups))
        means.append(np.mean([v for i in pick for v in groups[i]]))
    return float(np.mean([v for v, _ in per])), *np.percentile(means, [2.5, 97.5])


def main():
    types = {}
    path = config.DATA / "exploit_types.csv"
    if not path.exists():
        raise SystemExit("Run step 14 first (data/exploit_types.csv is missing).")
    for r in csv.DictReader(path.open()):
        types[(r["chain"], r["address"])] = r

    rows = load_corpus()
    print("Measuring size and DeFi words...")
    size_and_defi(rows)
    ordinary = [r for r in rows if r["split"] in ("eth_test_time", "bsc_test")]
    hacks = []
    for r in rows:
        if r["split"] != "exploit":
            continue
        t = types.get((r["chain"], r["address"]))
        if t is None or t["type"] == "EXCLUDE" or t.get("seen_in_training") == "1":
            continue
        r["incident"] = t["incident"]
        hacks.append(r)
    print(f"{len(hacks)} hacked contracts (after step-14 exclusions), {len(ordinary)} ordinary contracts")

    scores = {"Size (tokens)": {}, "DeFi words": {}}
    for r in rows:
        k = (r["split"], r["chain"], r["address"])
        scores["Size (tokens)"][k] = r["size"]
        scores["DeFi words"][k] = r["defi"]
    scores["Slither"] = {(r["split"], r["chain"], r["address"]): r["main4"] for r in rows}
    scores["Random Forest"] = rf_scores(rows)
    cb = codebert_scores(rows)
    if cb:
        scores["CodeBERT"] = cb
    names = ["Size (tokens)", "DeFi words", "Slither", "Random Forest"] + (["CodeBERT"] if cb else [])

    def sc(name):
        return lambda r: scores[name][(r["split"], r["chain"], r["address"])]

    # size deciles per chain, cut on the ordinary contracts
    edges = {c: np.quantile([r["size"] for r in ordinary if r["chain"] == c], np.linspace(0.1, 0.9, 9))
             for c in ("ethereum", "bsc")}

    def size_bin(r):
        return int(np.searchsorted(edges[r["chain"]], r["size"], "right"))

    rng = np.random.default_rng(config.RANDOM_SEED)
    out = []
    print("\nA. Tool labels (Slither main-4), ROC-AUC:")
    print(f"  {'score':16s} {'Ethereum 22-23':>15s} {'BSC':>8s}")
    for n in names:
        if n == "Slither":
            continue                              # Slither is the label here
        res = {}
        for split, label in (("eth_test_time", "Ethereum 22-23"), ("bsc_test", "BSC")):
            g = [r for r in rows if r["split"] == split]
            res[label] = roc_auc_score([r["main4"] for r in g], [sc(n)(r) for r in g])
            out.append({"task": "tool labels", "test": label, "score": n, "auc": round(res[label], 4)})
        print(f"  {n:16s} {res['Ethereum 22-23']:15.3f} {res['BSC']:8.3f}")

    print("\nB. Real hacks vs ordinary contracts of the same chain, AUC [95% CI]:")
    print(f"  {'score':16s} {'all ordinary':>24s} {'size-matched':>24s}")
    for n in names:
        a, alo, ahi = boot_ci(matched_auc(hacks, ordinary, sc(n)), rng)
        m, mlo, mhi = boot_ci(matched_auc(hacks, ordinary, sc(n), size_bin), rng)
        out.append({"task": "real hacks", "test": "all ordinary", "score": n,
                    "auc": round(a, 4), "lo": round(alo, 4), "hi": round(ahi, 4)})
        out.append({"task": "real hacks", "test": "size-matched", "score": n,
                    "auc": round(m, 4), "lo": round(mlo, 4), "hi": round(mhi, 4)})
        print(f"  {n:16s} {a:9.3f} [{alo:.3f}-{ahi:.3f}]   {m:9.3f} [{mlo:.3f}-{mhi:.3f}]")

    hs = np.median([r["size"] for r in hacks])
    os_ = np.median([r["size"] for r in ordinary])
    print(f"\nMedian size: hacked {hs:.0f} tokens, ordinary {os_:.0f} tokens.")
    from scipy.stats import spearmanr
    eth = [r for r in rows if r["split"] == "eth_test_time"]
    for n in names[2:]:
        rho = spearmanr([r["size"] for r in eth], [sc(n)(r) for r in eth]).correlation
        print(f"Correlation of {n} score with size on Ethereum 22-23 (Spearman): {rho:.2f}")
        out.append({"task": "correlation with size", "test": "Ethereum 22-23", "score": n, "auc": round(rho, 4)})

    (config.DATA / "results").mkdir(exist_ok=True)
    with (config.DATA / "results" / "trivial_baselines.csv").open("w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=["task", "test", "score", "auc", "lo", "hi"])
        w.writeheader()
        w.writerows(out)

    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
        plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 9})
        fig6(plt, out, names)
    except ImportError:
        print("matplotlib not installed: figure skipped")
    print("Saved data/results/trivial_baselines.csv")


def fig6(plt, out, names):
    get = {(o["task"], o["test"], o["score"]): o for o in out}
    cols = [("tool labels", "Ethereum 22-23", "Tool labels\nEthereum 2022-23"),
            ("tool labels", "BSC", "Tool labels\nBSC"),
            ("real hacks", "all ordinary", "Real hacks\nvs all contracts"),
            ("real hacks", "size-matched", "Real hacks\nvs same-size contracts")]
    fig, ax = plt.subplots(figsize=(7.2, 3.6))
    style(ax)
    ax.axvspan(1.5, 3.5, color="#f3f2ec", zorder=0)
    ax.axhline(0.5, color=MUTED, linestyle=(0, (4, 3)), linewidth=1)
    ax.text(-0.45, 0.507, "chance (0.5)", ha="left", va="bottom", fontsize=8, color=MUTED)
    offs = np.linspace(-0.28, 0.28, len(names))
    for off, n in zip(offs, names):
        color = COLORS.get(n, EXTRA.get(n))
        mark = MARKERS.get(n, EXTRA_MARK.get(n))
        xs, ys, lo, hi = [], [], [], []
        for i, (task, test, _) in enumerate(cols):
            o = get.get((task, test, n))
            if not o:
                continue
            xs.append(i + off)
            ys.append(o["auc"])
            lo.append(o["auc"] - o.get("lo", o["auc"]) if o.get("lo") is not None else 0)
            hi.append(o.get("hi", o["auc"]) - o["auc"] if o.get("hi") is not None else 0)
        ax.errorbar(xs, ys, yerr=[lo, hi], fmt=mark, ms=6, color=color, ecolor=color, elinewidth=1.2,
                    capsize=2, markeredgecolor="white", markeredgewidth=1, label=n, zorder=3)
    ax.set_xticks(range(len(cols)), [c[2] for c in cols])
    ax.set_xlim(-0.5, len(cols) - 0.5)
    ax.set_ylim(0.3, 1.0)
    ax.set_ylabel("ROC-AUC", color=INK)
    ax.legend(frameon=False, fontsize=8, loc="lower center", bbox_to_anchor=(0.5, 1.0), ncol=len(names))
    save(fig, "fig6_baselines")
    plt.close(fig)


if __name__ == "__main__":
    main()
