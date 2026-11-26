"""Figure 1 of the paper: study pipeline. Usage: python fig7_pipeline.py <output folder>"""
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import Circle, FancyArrowPatch, Rectangle

plt.rcParams.update({"font.family": "DejaVu Sans", "pdf.fonttype": 42})

INK, MUTED, LINE = "#1f1f1e", "#5f5e58", "#8a8983"
BLACK = {"edge": "#1f1f1e", "fill": "#f5f5f3", "dark": "#1f1f1e"}     # benchmark
TEAL = {"edge": "#1b9e77", "fill": "#ebf7f2", "dark": "#14735a"}       # part A
RED = {"edge": "#c2492b", "fill": "#fcefe9", "dark": "#9c3720"}        # real exploits
ORANGE = {"edge": "#e8672f", "fill": "#fff3ec", "dark": "#b44a1c"}     # part B (ours)

U = 20                       # drawing units per inch
W, H = 7.5, 4.15
fig = plt.figure(figsize=(W, H))
ax = fig.add_axes([0, 0, 1, 1])
ax.set_xlim(0, W * U)
ax.set_ylim(0, H * U)
ax.axis("off")


def rect(x, y, w, h, c, lw=0.8, fill=None, z=1):
    ax.add_patch(Rectangle((x, y), w, h, fc=fill or c["fill"], ec=c["edge"], lw=lw, zorder=z))


def card(x, y, w, h, title, lines, c, strong=False):
    rect(x, y, w, h, c, lw=1.8 if strong else 0.8)
    ax.text(x + 2, y + h - 2.2, title, ha="left", va="top", fontsize=7.6, fontweight="bold", color=c["dark"])
    ax.plot([x + 2, x + w - 2], [y + h - 6.4, y + h - 6.4], color=c["edge"], lw=0.6, alpha=0.6)
    ax.text(x + 2, y + h - 8.0, "\n".join(lines), ha="left", va="top", fontsize=6.5, color=INK,
            linespacing=1.38)


def arrow(p, q, color=LINE):
    ax.add_patch(FancyArrowPatch(p, q, arrowstyle="-|>", mutation_scale=7.5, color=color, lw=1.0,
                                 shrinkA=0, shrinkB=0, zorder=3))


def lane_header(x, y, letter, text):
    ax.text(x, y, f"{letter}. {text}", ha="left", va="center", fontsize=7.8, fontweight="bold", color=INK)


# ---- left: the leak-free benchmark (black) -------------------------------------------------
BX, BY, BW, BH = 2, 4, 39, 76
rect(BX, BY, BW, BH, BLACK, lw=1.0)
ax.add_patch(Rectangle((BX, BY + BH - 9), BW, 9, fc=INK, ec=INK, lw=1.0, zorder=2))
ax.text(BX + BW / 2, BY + BH - 4.5, "Leak-free benchmark", ha="center", va="center",
        fontsize=8, fontweight="bold", color="white", zorder=3)

steps = [
    ("Sample", ["Smart Contract Sanctuary", "Ethereum 20,439 · BSC 23,023"]),
    ("Date", ["Deployment block time", "(Etherscan, NodeReal)"]),
    ("Deduplicate", ["SHA-256 + MinHash, J ≥ 0.90,", "across both chains", "kept: ETH 10,523 · BSC 7,994"]),
    ("Split by time and chain", ["Train: Ethereum ≤ 2021", "Test: Ethereum 2022, 2023", "and BSC (cross-chain)",
                                 "Random split as reference"]),
]
y = BY + BH - 13
heights = [14, 14, 17.5, 20]
for i, ((title, body), hgt) in enumerate(zip(steps, heights), 1):
    ax.text(BX + 3, y, f"{i}. {title}", ha="left", va="top", fontsize=7.4, fontweight="bold", color=INK)
    ax.text(BX + 6.6, y - 4.4, "\n".join(body), ha="left", va="top", fontsize=6.4, color=MUTED, linespacing=1.38)
    y -= hgt

# ---- right: Part A, real exploits, Part B ---------------------------------------------------
X0, X1 = 48, 148
GAP = 6.5
CW = (X1 - X0 - 2 * GAP) / 3
xs = [X0 + i * (CW + GAP) for i in range(3)]

AY, AH = 50, 21
lane_header(X0, AY + AH + 3.6, "A", "Do detectors trained on tool labels find real exploits?")
card(xs[0], AY, CW, AH, "Tool labels", ["Slither 0.11.6, 4 label rules", "Semgrep, Decurity rules",
                                         "Slither checked against", "1,999 expert labels"], TEAL)
card(xs[1], AY, CW, AH, "Existing detectors", ["Slither, Semgrep", "Random Forest (TF-IDF)",
                                                "CodeBERT + logistic regr.", "Baselines: size, DeFi words"], TEAL)
card(xs[2], AY, CW, AH, "Evaluation", ["AUC on tool labels", "vs AUC on real exploits,",
                                        "matched by contract size", "(and by DeFi words)"], TEAL)

EY, EH = 33, 11
rect(X0, EY, X1 - X0, EH, RED, lw=1.0)
ax.text(X0 + 2, EY + EH - 2.2, "Real exploits (DeFiHackLabs)", ha="left", va="top", fontsize=7.6,
        fontweight="bold", color=RED["dark"])
ax.text(X1 - 2, EY + EH - 2.2, "227 contracts · 223 incidents", ha="right", va="top", fontsize=7.6,
        fontweight="bold", color=RED["dark"])
ax.text(X0 + 2, EY + 2.4, "245 hacked contracts  −  3 not smart-contract bugs  −  15 near-copies of training code",
        ha="left", va="bottom", fontsize=6.5, color=INK)

BYc, BHc = 4, 21
lane_header(X0, BYc + BHc + 3.6, "B", "Our detector")
card(xs[0], BYc, CW, BHc, "Behaviour features", ["32 features of function", "behaviour: open functions,",
                                                  "price reads, payouts,", "callbacks, guards,", "8 risky combinations"], ORANGE)
card(xs[1], BYc, CW, BHc, "DeFi-LR (ours)", ["+ design-free variant", "Logistic regression", "Train: hacks ≤ 2024 + 50",
                                              "size-matched ordinary each"],
     ORANGE, strong=True)
card(xs[2], BYc, CW, BHc, "Tests", ["Standard: vs contracts", "deployed before mid-2023",
                                     "Era-matched: train with", "2024, test vs 2025–26", "+ rolling origin, checks"], ORANGE)

# ---- arrows ---------------------------------------------------------------------------------
for row_y, row_h in ((AY, AH), (BYc, BHc)):
    mid = row_y + row_h / 2
    arrow((BX + BW, mid), (X0, mid), color=INK)                          # benchmark feeds both lanes
    for i in range(2):
        arrow((xs[i] + CW, mid), (xs[i + 1], mid))
arrow((xs[2] + CW / 2, EY + EH), (xs[2] + CW / 2, AY), color=RED["edge"])          # exploits -> evaluation
BX1 = xs[0] + CW - 6                                                                # clear of the lane-B heading
arrow((BX1, EY), (BX1, BYc + BHc), color=RED["edge"])                              # exploits -> features
arrow((xs[2] + CW / 2, EY), (xs[2] + CW / 2, BYc + BHc), color=RED["edge"])        # exploits -> tests
ax.text(BX1 + 1.4, (EY + BYc + BHc) / 2, "train ≤ 2024", ha="left", va="center", fontsize=6, color=RED["dark"])
ax.text(xs[2] + CW / 2 + 1.4, (EY + BYc + BHc) / 2, "test 2025–26", ha="left", va="center",
        fontsize=6, color=RED["dark"])

out = Path(sys.argv[1]) if len(sys.argv) > 1 else Path(".")
out.mkdir(parents=True, exist_ok=True)
fig.savefig(out / "fig1_pipeline.png", dpi=300, bbox_inches="tight", pad_inches=0.03)
fig.savefig(out / "fig1_pipeline.pdf", bbox_inches="tight", pad_inches=0.03)
print(f"  saved {out / 'fig1_pipeline'}.png and .pdf")
