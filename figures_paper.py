"""Collect the figures of the paper under their final numbers and draw Figure 11.

Run after steps 22-28:  python figures_paper.py
Writes data/figures/paper_final/Figure_01.png ... Figure_11.png (and .pdf where available).
Figure 1 is drawn by fig7_pipeline.py; Figure 11 is drawn here from data/results/era_matched.csv
and data/results/recent_ordinary.csv.
"""
import csv
import shutil
import subprocess
import sys

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

import config

FIG = config.DATA / "figures"
OUT = FIG / "paper_final"
MAP = {2: "fig2_duplicates", 3: "fig3_similarity", 4: "fig4_slither_vs_experts", 5: "fig1_headline",
       6: "fig5_attack_types", 7: "fig6_baselines", 8: "fig8_method", 9: "fig10_rolling", 10: "fig9_ablation"}


def rows(name):
    return list(csv.DictReader((config.DATA / "results" / name).open()))


def figure11():
    era = {(r["exploits"], r["method"]): r for r in rows("era_matched.csv")}
    rec = {(r["ordinary_pool"], r["method"]): r for r in rows("recent_ordinary.csv")}
    old_pool = next(k[0] for k in rec if k[0].startswith("Paper pool"))
    new_pool = next(k[0] for k in rec if "2025-2026 only" in k[0])
    v = lambda r: (float(r["auc_or_diff"] if "auc_or_diff" in r else r["auc_size_matched"]), float(r["lo"]), float(r["hi"]))
    P = "paper setting (old ordinary)"
    methods = ["DeFi-LR", "Design-free LR", "DeFi words", "Semgrep\nfindings", "Size"]
    std = [v(era[(P, "DeFi-LR (paper training)")]), v(rec[(old_pool, "Design-free LR")]), v(era[(P, "DeFi words")]),
           v(era[(P, "Semgrep findings")]) if (P, "Semgrep findings") in era else None, v(era[(P, "Size")])]
    mid = [v(era[("all chains", "DeFi-LR (paper training)")]), v(rec[(new_pool, "Design-free LR")]), None, None, None]
    new = [v(era[("all chains", m)]) if ("all chains", m) in era else None for m in
           ("DeFi-LR (era-matched)", "Design-free LR (era-matched)", "DeFi words", "Semgrep findings", "Size")]
    plt.rcParams["font.family"] = "DejaVu Sans"
    fig, ax = plt.subplots(figsize=(7.6, 4.1), dpi=300)
    series = [(std, -0.22, "#9a9893", "o", "#9a9893",
               "Standard setting: standard training, ordinary contracts deployed before mid-2023"),
              (mid, 0.0, "#5f5e58", "s", "white", "Standard training, ordinary contracts deployed in 2025–2026"),
              (new, 0.22, "#e8672f", "o", "#e8672f",
               "Era-matched: training with 2024 contracts, ordinary contracts deployed in 2025–2026")]
    for vals, dx, col, mk, face, lab in series:
        pts = [(i + dx, x) for i, x in enumerate(vals) if x]
        ax.errorbar([p[0] for p in pts], [p[1][0] for p in pts],
                    yerr=[[p[1][0] - p[1][1] for p in pts], [p[1][2] - p[1][0] for p in pts]],
                    fmt=mk, ms=5.5, capsize=2.5, lw=1.2, color=col, mfc=face, mec=col, mew=1.2, label=lab, zorder=3)
    ax.axhline(0.5, color="#5f5e58", lw=0.8, ls="--", zorder=1)
    ax.text(len(methods) - 0.5, 0.503, "chance", ha="right", va="bottom", fontsize=8, color="#5f5e58")
    ax.set_xticks(np.arange(len(methods)))
    ax.set_xticklabels(methods, fontsize=9.5)
    ax.set_ylabel("Size-matched ROC-AUC\n(109 exploits, 2025–2026)", fontsize=9.5)
    ax.set_ylim(0.45, 0.80)
    ax.set_xlim(-0.6, len(methods) - 0.4)
    ax.grid(axis="y", color="#e8e6e0", lw=0.6, zorder=0)
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)
    ax.legend(loc="upper center", bbox_to_anchor=(0.5, -0.16), frameon=False, fontsize=8.3, ncol=1)
    fig.tight_layout()
    for ext in ("png", "pdf"):
        fig.savefig(OUT / f"Figure_11.{ext}", bbox_inches="tight")


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    subprocess.run([sys.executable, "fig7_pipeline.py", str(OUT)], check=True)
    for ext in ("png", "pdf"):
        src = OUT / f"fig1_pipeline.{ext}"
        if src.exists():
            src.replace(OUT / f"Figure_01.{ext}")
    for n, name in MAP.items():
        for ext in ("png", "pdf"):
            src = FIG / f"{name}.{ext}"
            if src.exists():
                shutil.copy2(src, OUT / f"Figure_{n:02d}.{ext}")
    figure11()
    print(f"Saved Figures 1-11 in {OUT}")


if __name__ == "__main__":
    main()
