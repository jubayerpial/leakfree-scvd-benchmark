"""
Step 17 - Label mix, label sensitivity, and Figures 3 (redrawn) and 4

Part 1  Why BSC scores higher (continued). Step 16 showed it is not similarity to the
        training code or size. Here: WHICH Slither warnings make a contract "vulnerable"
        (main-4) on each chain. For every positive contract its pattern is the set of
        main-4 classes it has (e.g. "timestamp only"). We report the pattern mix per chain,
        the AUC for each pattern, and the BSC AUC after giving BSC Ethereum's pattern mix.

Part 2  Label sensitivity. The main results use the main-4 label. Here the same models
        are retrained with the other rules (timestamp only, loose = any class, strict =
        High impact + High confidence) and evaluated on tool labels and on real hacks
        (all contracts and 50-nearest-by-size). If the headline holds for every rule,
        it does not depend on our label choice.

Part 3  Figure 4: Slither vs human experts (data/label_validation.csv from step 9).
        Figure 3 is redrawn with direct line labels (easier to read).

Output: data/results/label_mix.csv, label_sensitivity.csv,
        data/figures/fig3_similarity (redrawn), fig4_slither_vs_experts
Run steps 14-16 first.
"""
import csv
from collections import Counter, defaultdict

import numpy as np
from sklearn.metrics import roc_auc_score

import config
from step14_exploit_analysis import COLORS, INK, MARKERS, MUTED, GRID, load_corpus, save, style
from step15_trivial_baselines import boot_ci, size_and_defi
from step16_robustness_bsc import BANDS, matched_per_hack

MAIN4 = ["reentrancy", "timestamp", "unchecked_call", "arbitrary_send"]
LABELS = ["main4", "timestamp", "loose", "strict"]
LABEL_NAMES = {"main4": "main-4 (primary)", "timestamp": "timestamp only", "loose": "loose (any class)",
               "strict": "strict (High/High)"}
SEEDS = 3


def key(r):
    return (r["split"], r["chain"], r["address"])


def pattern(r):
    cls = [c for c in MAIN4 if r.get(c) == 1]
    if not cls:
        return "none"
    return " + ".join(cls) + (" only" if len(cls) == 1 else "")


# ---------------------------------------------------------------------------------
def build_models(rows):
    """Random Forest (features built once) and CodeBERT vectors; trained per label later."""
    from step11_random_forest import Setting
    for r in rows:
        r["y"] = r["main4"]
    by = defaultdict(list)
    for r in rows:
        by[r["split"]].append(r)
    others = [by["eth_test_time"], by["bsc_test"], by["exploit"]]
    print("Random Forest: building features (a few minutes)...")
    st = Setting(by["eth_train"], by["eth_val"], others)
    emb = config.DATA / "emb"
    X = None
    parts = sorted(emb.glob("part_*.npy")) if emb.exists() else []
    if parts:
        X = np.concatenate([np.load(p) for p in parts])
        if len(X) != len(rows):
            print("CodeBERT vectors do not match the corpus: CodeBERT left out.")
            X = None
    return st, by, others, X


def rf_scores_for(st, by, others, label, seeds):
    st.ytr = [r[label] for r in by["eth_train"]]
    out = []
    for seed in range(seeds):
        score, _ = st.fit(seed)
        d = {}
        for g in others:
            for r, s in zip(g, score(g)):
                d[key(r)] = float(s)
        out.append(d)
    return out


def cb_scores_for(rows, X, label):
    from sklearn.linear_model import LogisticRegression
    from sklearn.pipeline import make_pipeline
    from sklearn.preprocessing import StandardScaler
    y = np.array([r[label] for r in rows])
    tr = [i for i, r in enumerate(rows) if r["split"] == "eth_train"]
    clf = make_pipeline(StandardScaler(), LogisticRegression(C=0.1, class_weight="balanced", max_iter=3000))
    clf.fit(X[tr], y[tr])
    s = clf.predict_proba(X)[:, 1]
    return {key(r): float(v) for r, v in zip(rows, s)}


# ---------------------------------------------------------------------------------
def main():
    types_path = config.DATA / "exploit_types.csv"
    labels_path = config.DATA / "labels.csv"
    for p in (types_path, labels_path):
        if not p.exists():
            raise SystemExit(f"Missing {p.name}: run the earlier steps first.")
    types = {(r["chain"], r["address"]): r for r in csv.DictReader(types_path.open())}
    classes = {}
    for r in csv.DictReader(labels_path.open()):
        classes[(r["chain"], r["address"])] = {c: int(r[c]) if r.get(c) not in ("", None) else 0 for c in MAIN4}

    rows = load_corpus()
    size_and_defi(rows)
    for r in rows:
        r.update(classes.get((r["chain"], r["address"]), {c: 0 for c in MAIN4}))
    eth = [r for r in rows if r["split"] == "eth_test_time"]
    bsc = [r for r in rows if r["split"] == "bsc_test"]
    ordinary = eth + bsc
    hacks = []
    for r in rows:
        t = types.get((r["chain"], r["address"])) if r["split"] == "exploit" else None
        if t and t["type"] != "EXCLUDE" and t.get("seen_in_training") != "1":
            r["incident"] = t["incident"]
            hacks.append(r)

    st, by, others, X = build_models(rows)
    rng = np.random.default_rng(config.RANDOM_SEED)
    results = config.DATA / "results"
    results.mkdir(exist_ok=True)

    # main-4 scores (seed 0) for Part 1
    rf0 = rf_scores_for(st, by, others, "main4", 1)[0]
    models = {"Random Forest": lambda r: rf0[key(r)]}
    if X is not None:
        cb0 = cb_scores_for(rows, X, "main4")
        models["CodeBERT"] = lambda r: cb0[key(r)]

    # ---- Part 1
    print("\nPART 1 - Which Slither warnings make a contract 'vulnerable' (main-4)?")
    print(f"  {'':24s} {'Ethereum':>9s} {'BSC':>9s}   (share of all test contracts)")
    out1 = []
    for c in MAIN4:
        e, b = np.mean([r[c] for r in eth]), np.mean([r[c] for r in bsc])
        print(f"  {c:24s} {e:9.0%} {b:9.0%}")
        out1.append({"part": "class share", "pattern": c, "chain": "both", "eth": round(e, 4), "bsc": round(b, 4)})

    pe = Counter(pattern(r) for r in eth if r["main4"])
    pb = Counter(pattern(r) for r in bsc if r["main4"])
    ne, nb = sum(pe.values()), sum(pb.values())
    top = [p for p, _ in (pe + pb).most_common()]
    print(f"\n  Pattern of the positive contracts (share of positives; n = {ne:,} Ethereum, {nb:,} BSC):")
    print(f"  {'pattern':42s} {'ETH':>6s} {'BSC':>6s}" + "".join(f"{'ETH ' + m[:6]:>12s}{'BSC ' + m[:6]:>12s}"
                                                          for m in models))
    for p in top:
        if pe[p] + pb[p] < 30:
            continue
        line = f"  {p:42s} {pe[p] / ne:6.0%} {pb[p] / nb:6.0%}"
        row = {"part": "pattern", "pattern": p, "chain": "both", "eth": round(pe[p] / ne, 4), "bsc": round(pb[p] / nb, 4)}
        for m, f in models.items():
            for cname, g in (("eth", eth), ("bsc", bsc)):
                sub = [r for r in g if not r["main4"] or pattern(r) == p]
                ys = [r["main4"] for r in sub]
                a = roc_auc_score(ys, [f(r) for r in sub]) if 0 < sum(ys) < len(ys) and sum(ys) >= 20 else float("nan")
                row[f"auc_{cname}_{m}"] = round(a, 4)
                line += f"{a:12.3f}"
        out1.append(row)
        print(line)

    print("\n  BSC AUC before and after giving BSC positives Ethereum's pattern mix:")
    for m, f in models.items():
        w = np.array([1.0 if not r["main4"] else (pe[pattern(r)] / ne) / (pb[pattern(r)] / nb) for r in bsc])
        e = roc_auc_score([r["main4"] for r in eth], [f(r) for r in eth])
        b = roc_auc_score([r["main4"] for r in bsc], [f(r) for r in bsc])
        bw = roc_auc_score([r["main4"] for r in bsc], [f(r) for r in bsc], sample_weight=w)
        print(f"  {m:14s} ETH {e:.3f} | BSC {b:.3f} -> with Ethereum's pattern mix {bw:.3f}")
        out1.append({"part": "reweighted", "pattern": m, "chain": "bsc", "eth": round(e, 4), "bsc": round(b, 4),
                     "bsc_reweighted": round(bw, 4)})
    fields = sorted({k for o in out1 for k in o}, key=lambda k: (k not in ("part", "pattern", "chain"), k))
    with (results / "label_mix.csv").open("w", newline="") as fh:
        wr = csv.DictWriter(fh, fieldnames=fields)
        wr.writeheader()
        wr.writerows(out1)

    # ---- Part 2
    print(f"\nPART 2 - Does the headline depend on the label rule? (RF: mean of {SEEDS} seeds)")
    out2 = []
    for label in LABELS:
        ntr = sum(r[label] for r in by["eth_train"])
        print(f"\n  Label {LABEL_NAMES[label]}  (training positives {ntr:,} of {len(by['eth_train']):,}; "
              f"positive rate ETH test {np.mean([r[label] for r in eth]):.0%}, BSC {np.mean([r[label] for r in bsc]):.0%})")
        if ntr < 30:
            print("    too few training positives: skipped")
            continue
        rf = rf_scores_for(st, by, others, label, SEEDS)
        sc = {"Random Forest": lambda r, rf=rf: np.mean([d[key(r)] for d in rf])}
        if X is not None:
            cb = cb_scores_for(rows, X, label)
            sc["CodeBERT"] = lambda r, cb=cb: cb[key(r)]
        for m, f in sc.items():
            te = roc_auc_score([r[label] for r in eth], [f(r) for r in eth])
            tb = roc_auc_score([r[label] for r in bsc], [f(r) for r in bsc])
            ha, hlo, hhi = boot_ci(matched_per_hack(hacks, ordinary, f, "bins1"), rng)
            na, nlo, nhi = boot_ci(matched_per_hack(hacks, ordinary, f, "nn50"), rng)
            print(f"    {m:14s} tool labels ETH {te:.3f}  BSC {tb:.3f} | real hacks {ha:.3f} [{hlo:.3f}-{hhi:.3f}]"
                  f"  size-matched {na:.3f} [{nlo:.3f}-{nhi:.3f}]")
            out2.append({"label": label, "model": m, "train_positives": ntr, "tool_eth": round(te, 4),
                         "tool_bsc": round(tb, 4), "hacks": round(ha, 4), "hacks_lo": round(hlo, 4),
                         "hacks_hi": round(hhi, 4), "hacks_size_matched": round(na, 4),
                         "hsm_lo": round(nlo, 4), "hsm_hi": round(nhi, 4)})
    with (results / "label_sensitivity.csv").open("w", newline="") as fh:
        wr = csv.DictWriter(fh, fieldnames=list(out2[0]))
        wr.writeheader()
        wr.writerows(out2)

    # ---- Part 3
    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
        plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 9})
        print("\nFigures:")
        fig3_redraw(plt)
        fig4_experts(plt)
    except ImportError:
        print("matplotlib not installed: figures skipped")
    print("\nSaved data/results/label_mix.csv and label_sensitivity.csv")


# ---------------------------------------------------------------------------------
def fig3_redraw(plt):
    path = config.DATA / "results" / "bsc_explained.csv"
    if not path.exists():
        print("  fig3 skipped: run step 16 first")
        return
    rows = [r for r in csv.DictReader(path.open()) if r["part"] == "band"]
    fig, (ax, ax2) = plt.subplots(1, 2, figsize=(7.4, 3.3), gridspec_kw={"width_ratios": [1.7, 1]})
    style(ax)
    style(ax2)
    x = np.arange(len(BANDS))
    for m in ("Random Forest", "CodeBERT"):
        for cname, ls in (("Ethereum", "-"), ("BSC", (0, (4, 2)))):
            v = [next((float(r["auc"]) for r in rows if r["chain"] == cname and r["model"] == m
                       and r["band"] == b[2] and r["auc"] not in ("", "nan")), np.nan) for b in BANDS]
            if all(np.isnan(v)):
                continue
            ax.plot(x, v, linestyle=ls, marker=MARKERS[m], color=COLORS[m], ms=5, linewidth=1.6,
                    markeredgecolor="white")
            last = max(i for i, val in enumerate(v) if not np.isnan(val))
            ax.text(x[last] + 0.12, v[last], f"{'RF' if m == 'Random Forest' else m}, {cname}",
                    va="center", fontsize=7.5, color=INK)
    ax.set_xticks(x, [b[2] for b in BANDS])
    ax.set_xlim(-0.3, len(BANDS) + 0.55)
    ax.set_xlabel("Similarity to the closest training contract", color=INK)
    ax.set_ylabel("ROC-AUC (tool labels)", color=INK)
    ax.set_title("a) Score by similarity (solid = Ethereum, dashed = BSC)", fontsize=8.5, color=INK, loc="left")
    w = 0.38
    for off, cname, col in ((-w / 2, "Ethereum", "#2a78d6"), (w / 2, "BSC", "#9ec5f4")):
        n = [next((int(r["n"]) for r in rows if r["chain"] == cname and r["model"] == "Random Forest"
                   and r["band"] == b[2] and r["n"] not in ("", None)), 0) for b in BANDS]
        tot = sum(n) or 1
        ax2.bar(x + off, [v / tot for v in n], width=w, color=col, edgecolor="white", linewidth=1.5, label=cname)
    ax2.set_xticks(x, [b[2] for b in BANDS], fontsize=7)
    ax2.set_ylabel("Share of test contracts", color=INK)
    ax2.set_xlabel("Similarity band", color=INK)
    ax2.yaxis.set_major_formatter(plt.FuncFormatter(lambda v, _: f"{v:.0%}"))
    ax2.legend(frameon=False, fontsize=7.5)
    ax2.set_title("b) Same mix on both chains", fontsize=8.5, color=INK, loc="left")
    fig.tight_layout()
    save(fig, "fig3_similarity")
    plt.close(fig)


def wilson(k, n, z=1.96):
    if n == 0:
        return np.nan, np.nan
    p = k / n
    d = 1 + z * z / n
    c = (p + z * z / (2 * n)) / d
    h = z * np.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / d
    return c - h, c + h


def fig4_experts(plt):
    path = config.DATA / "label_validation.csv"
    if not path.exists():
        print("  fig4 skipped: run step 9 first")
        return
    rows = list(csv.DictReader(path.open()))
    per = [r for r in rows if r["rule"].startswith("loose") and r["category"] != "any"]
    per = [r for r in per if int(r["tp"]) + int(r["fn"]) >= 5]
    per.sort(key=lambda r: float(r["recall"]))
    if not per:
        print("  fig4 skipped: no per-category rows")
        return
    fig, ax = plt.subplots(figsize=(6.4, 0.5 * len(per) + 1.3))
    style(ax)
    ax.grid(axis="y", visible=False)
    ax.grid(axis="x", color=GRID, linewidth=0.8)
    y = np.arange(len(per))
    for yy in y:
        ax.axhline(yy, color=GRID, linewidth=0.6, zorder=1)
    for off, metric, color, mark, kn in ((0.14, "precision", "#2a78d6", "o", lambda r: (int(r["tp"]), int(r["tp"]) + int(r["fp"]))),
                                         (-0.14, "recall", "#eb6834", "D", lambda r: (int(r["tp"]), int(r["tp"]) + int(r["fn"])))):
        v = np.array([float(r[metric]) for r in per])
        ci = np.array([wilson(*kn(r)) for r in per])
        ax.errorbar(v, y + off, xerr=[v - ci[:, 0], ci[:, 1] - v], fmt=mark, ms=6, color=color, ecolor=color,
                    elinewidth=1.2, capsize=2, markeredgecolor="white", markeredgewidth=1, zorder=3,
                    label=metric.capitalize())
    ax.set_yticks(y, [f"{r['category'].replace('_', ' ')} (experts: {int(r['tp']) + int(r['fn'])})" for r in per])
    ax.set_xlim(-0.03, 1.03)
    ax.set_xlabel("Slither compared with human experts (95% CI)", color=INK)
    ax.legend(frameon=False, fontsize=8, loc="lower center", bbox_to_anchor=(0.5, 1.0), ncol=2)
    save(fig, "fig4_slither_vs_experts")
    plt.close(fig)


if __name__ == "__main__":
    main()
