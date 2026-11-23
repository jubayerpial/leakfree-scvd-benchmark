"""Figure 1 of the paper: study pipeline. Usage: python fig7_pipeline.py <output folder>"""
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch, FancyArrowPatch
plt.rcParams.update({"font.family": "DejaVu Sans"})
INK, MUTED = "#1f1f1e", "#6b6a64"
FC = {"data": "#eef4fc", "label": "#eaf7f1", "exp": "#fdf1ea", "eval": "#f3f2ec", "ours": "#fde4d6"}
EC = {"data": "#2a78d6", "label": "#1baf7a", "exp": "#eb6834", "eval": "#6b6a64", "ours": "#eb6834"}

fig, ax = plt.subplots(figsize=(7.4, 5.0))
ax.set_xlim(0, 100); ax.set_ylim(0, 66); ax.axis("off")

def box(x, y, w, h, title, body, kind, bold=False, fs=6.5):
    ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0.2,rounding_size=1.2",
                                fc=FC[kind], ec=EC[kind], lw=1.8 if bold else 0.9))
    ax.text(x + w / 2, y + h - 1.3, title, ha="center", va="top", fontsize=7.4, fontweight="bold", color=INK)
    ax.text(x + w / 2, y + h - 4.4, body, ha="center", va="top", fontsize=fs, color=INK, linespacing=1.3)
    return (x, y, w, h)

def pt(b, s):
    x, y, w, h = b
    return {"r": (x + w, y + h / 2), "l": (x, y + h / 2), "t": (x + w / 2, y + h), "b": (x + w / 2, y)}[s]

def arrow(p, q):
    ax.add_patch(FancyArrowPatch(p, q, arrowstyle="-|>", mutation_scale=8, color=MUTED, lw=0.9,
                                 shrinkA=2, shrinkB=2))

# column headers
for x, t in ((15, "1  Data"), (46, "2  Ground truth"), (81.5, "3  Real exploits & our method")):
    ax.text(x, 65.2, t, ha="center", va="center", fontsize=7.6, color=MUTED, fontweight="bold")

# column 1: data
c1 = box(2, 52, 26, 11, "Contracts", "Smart Contract Sanctuary\nEthereum 20,439 · BSC 23,023", "data")
c2 = box(2, 39, 26, 10, "Deployment dates", "Etherscan API (Ethereum)\nNodeReal API (BSC)", "data")
c3 = box(2, 25, 26, 11, "Deduplication", "SHA-256 + MinHash (J ≥ 0.90)\nacross chains, earliest kept\nETH 10,523 · BSC 7,994", "data")
c4 = box(2, 2, 26, 20, "Splits", "Train: Ethereum ≤ 2021\nTime test: Ethereum 2022, 2023\nChain test: BSC\nRandom split\n(optimistic reference)", "data")
for a, b in ((c1, c2), (c2, c3), (c3, c4)):
    arrow(pt(a, "b"), pt(b, "t"))

# column 2: tool labels
m1 = box(32, 50, 28, 13, "Tool labels", "Slither 0.11.6 on all splits\nmain-4 (primary), strict,\nloose, timestamp", "label")
m2 = box(32, 34, 24, 13, "Label validity", "vs 1,999 contracts labelled\nby experts (Salzano et al.)\nprecision / recall per class", "label")
m3 = box(32, 2, 28, 28, "A. Existing detectors", "Slither\nRandom Forest (TF-IDF)\nCodeBERT (frozen) + LR\nBaselines: size, DeFi words\n\nAUC on tool labels\nvs AUC on real hacks\n(size- and DeFi-matched)", "eval")
arrow(pt(m1, "b"), (44, 47))
arrow((44, 34), (44, 30))
arrow(pt(c4, "r"), pt(m3, "l"))

# column 3: exploits and our method
r1 = box(64, 46, 35, 17, "Real exploits (DeFiHackLabs)", "245 hacked contracts\n− 3 non-contract incidents\n− 15 near-copies of training code\n= 227 contracts, 223 incidents", "exp")
r2 = box(64, 21, 35, 21, "B. Our detector", "32 DeFi-behaviour features\n(open functions, price reads, payouts,\ncallbacks, risky combinations)\nLogistic regression trained on\nhacks ≤ 2024 + size-matched\nordinary contracts", "ours", bold=True)
r3 = box(64, 2, 35, 16, "Checks", "Unseen hacks 2025–26\nSame-era test (2022–23)\nSize + DeFi matching · similar\nprojects removed · permutation · ablation", "eval", fs=6.2)
arrow(pt(r1, "b"), pt(r2, "t"))
arrow(pt(r2, "b"), pt(r3, "t"))
arrow((64, 48), (60.5, 30.5))

import sys
from pathlib import Path
out = Path(sys.argv[1]) if len(sys.argv) > 1 else Path(".")
out.mkdir(parents=True, exist_ok=True)
fig.savefig(out / "fig1_pipeline.png", dpi=300, bbox_inches="tight")
fig.savefig(out / "fig1_pipeline.pdf", bbox_inches="tight")
print(f"  saved {out / 'fig1_pipeline'}.png and .pdf")
