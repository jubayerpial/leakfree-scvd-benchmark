"""
Step 22 - Final check: one missing number, every result in one file, figures under paper numbers

1. Paired same-era comparison (Section 6.4): DeFi-LR trained on exploits outside 2022-23 vs
   DeFi words, Random Forest (strict) and size, on the 2022-23 exploits, size-matched and
   size+DeFi-matched; difference with a paired incident bootstrap.
2. data/results/ALL_RESULTS.txt: every results CSV pasted together, so every number in the
   paper can be checked against the data.
3. data/figures/paper/: Figures 1-9 as PNG (300 dpi) and PDF under their paper numbers.

Run steps 14-21 first (their result files are read, not recomputed).
"""
import csv
import shutil
import subprocess
import sys

import numpy as np

import config
from step14_exploit_analysis import load_corpus
from step15_trivial_baselines import size_and_defi
from step16_robustness_bsc import matched_per_hack
from step17_labels_sensitivity import build_models, rf_scores_for
from step19_defi_model import FEATS, K_NEG, incident_boot, key, load_features, nearest_by_size
from step20_method_checks import matched_2d, score_dict, train_lr

PAPER_FIGS = [("fig2_duplicates", 2), ("fig3_similarity", 3), ("fig4_slither_vs_experts", 4),
              ("fig1_headline", 5), ("fig5_attack_types", 6), ("fig6_baselines", 7),
              ("fig8_method", 8), ("fig9_ablation", 9)]


def paired_same_era():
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
    ordinary = [r for r in rows if r["split"] in ("eth_test_time", "bsc_test") and key(r) in F]
    half = np.random.default_rng(config.RANDOM_SEED).random(len(ordinary)) < 0.5     # same split as steps 19-21
    pool_train = [r for r, h in zip(ordinary, half) if h]
    pool_eval = [r for r, h in zip(ordinary, half) if not h]
    era = [r for r in hacks if r["date"][:4] in ("2022", "2023")]
    rest = [r for r in hacks if r["date"][:4] not in ("2022", "2023")]
    pool_era = [r for r in pool_eval if r["year"] in ("2022", "2023")]
    m = train_lr(rest, nearest_by_size(rest, pool_train, K_NEG), F, FEATS)
    ours = score_dict(m, era + pool_era, F, FEATS)
    others = {"DeFi words": {key(r): r["defi"] for r in rows}, "Size (tokens)": {key(r): r["size"] for r in rows}}
    st, by, oth, _ = build_models(rows)
    if sum(r["strict"] for r in by["eth_train"]) >= 30:
        others["Random Forest (strict)"] = rf_scores_for(st, by, oth, "strict", 1)[0]
    out = []
    print(f"\n1. SAME ERA, paired: {len(era)} exploits from 2022-23 vs {len(pool_era):,} ordinary contracts")
    for how, fn in (("size-matched", lambda s: matched_per_hack(era, pool_era, lambda r: s[key(r)], "nn50")),
                    ("size+DeFi-matched", lambda s: matched_2d(era, pool_era, lambda r: s[key(r)]))):
        mine = fn(ours)
        for n, s in others.items():
            d, lo, hi, p = incident_boot(mine, rng, paired=fn(s))
            print(f"  {how:18s} DeFi-LR minus {n:24s} {d:+.3f} [{lo:+.3f} to {hi:+.3f}]  p={p:.3f}")
            out.append({"matching": how, "other": n, "diff": round(d, 4), "lo": round(lo, 4), "hi": round(hi, 4),
                        "p": round(p, 4), "n_hacks": len(era)})
    with (config.DATA / "results" / "same_era_pairs.csv").open("w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=list(out[0]))
        w.writeheader()
        w.writerows(out)


def collect_results():
    res = config.DATA / "results"
    files = sorted(p for p in res.glob("*.csv"))
    extra = [config.DATA / "label_validation.csv", config.DATA / "exploit_types.csv"]
    target = res / "ALL_RESULTS.txt"
    with target.open("w") as out:
        for p in files + [e for e in extra if e.exists()]:
            out.write(f"\n===== {p.name} =====\n")
            out.write(p.read_text())
    print(f"\n2. Wrote {target.relative_to(config.ROOT)} ({len(files) + 2} files)")


def paper_figures():
    src = config.DATA / "figures"
    dst = src / "paper"
    dst.mkdir(parents=True, exist_ok=True)
    print(f"\n3. Paper figures in {dst.relative_to(config.ROOT)}:")
    subprocess.run([sys.executable, "fig7_pipeline.py", str(dst)], check=False)
    for name, num in PAPER_FIGS:
        for ext in ("png", "pdf"):
            f = src / f"{name}.{ext}"
            if f.exists():
                shutil.copy(f, dst / f"fig{num}_{name.split('_', 1)[1]}.{ext}")
            else:
                print(f"  MISSING {f.name} - run the step that makes it")
        print(f"  Figure {num} <- {name}")


if __name__ == "__main__":
    paired_same_era()
    collect_results()
    paper_figures()
    print("\nDone. Send data/results/ALL_RESULTS.txt and the text above.")
