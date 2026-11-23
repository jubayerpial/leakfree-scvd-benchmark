"""
Step 21 - Rule out the age shortcut, and an exact permutation p-value

Step 20 found that the model scores 2023 ordinary contracts somewhat higher than 2022 ones
(AUC 0.60). Test hacks (2025-26) are newer than the ordinary contracts (2022-23), so part
of the result could be "newer code" rather than "vulnerable code".

Test A  SAME-ERA TEST. Hacks from incidents in 2022-2023 (the same years as the ordinary
        contracts) are held out. The model is trained on all OTHER hacks (up to 2021 and
        2024-2026) with the same size-matched negatives, then tested on the 2022-23 hacks
        against 2022-23 ordinary contracts. Ages are equal, so age cannot help. Test hacks
        similar to a training hack (Jaccard >= 0.5) are also removed in a second line.
        Baselines are scored on exactly the same test.
Test B  2025-26 hacks scored by the step-19 model against ONLY 2022 ordinary contracts and
        against ONLY 2023 ordinary contracts (size-matched). If age drives the result, the
        AUC against 2023 is clearly lower.
Test C  200 models trained on SHUFFLED labels -> exact permutation p-value for the
        size-matched AUC of the real model on 2025-26 hacks.

Output: data/results/age_checks.csv
"""
import csv

import numpy as np

import config
import textnorm as tn
from step14_exploit_analysis import load_corpus
from step15_trivial_baselines import size_and_defi
from step16_robustness_bsc import matched_per_hack
from step17_labels_sensitivity import build_models, cb_scores_for, rf_scores_for
from step19_defi_model import FEATS, K_NEG, TRAIN_END, incident_boot, key, load_features, nearest_by_size
from step20_method_checks import matched_2d, score_dict, train_lr

N_PERM = 200


def report(name, s, test, pool, rng, out, label):
    f = lambda r: s[key(r)]
    a, lo, hi, _ = incident_boot(matched_per_hack(test, pool, f, "nn50"), rng)
    d, dlo, dhi, _ = incident_boot(matched_2d(test, pool, f), rng)
    print(f"  {name:28s} size-matched {a:.3f} [{lo:.3f}-{hi:.3f}]   size+DeFi-matched {d:.3f} [{dlo:.3f}-{dhi:.3f}]")
    out.append({"test": label, "method": name, "n_hacks": len(test), "size_matched": round(a, 4), "sm_lo": round(lo, 4),
                "sm_hi": round(hi, 4), "size_defi_matched": round(d, 4), "sdm_lo": round(dlo, 4), "sdm_hi": round(dhi, 4)})
    return a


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
    ordinary = [r for r in rows if r["split"] in ("eth_test_time", "bsc_test") and key(r) in F]
    half = np.random.default_rng(config.RANDOM_SEED).random(len(ordinary)) < 0.5     # same split as steps 19-20
    pool_train = [r for r, h in zip(ordinary, half) if h]
    pool_eval = [r for r, h in zip(ordinary, half) if not h]
    out = []

    st, by, oth, X = build_models(rows)
    base = {"DeFi words": {key(r): r["defi"] for r in rows},
            "Size (tokens)": {key(r): r["size"] for r in rows},
            "Slither (main-4)": {key(r): r["main4"] for r in rows}}
    if sum(r["strict"] for r in by["eth_train"]) >= 30:
        base["Random Forest (strict)"] = rf_scores_for(st, by, oth, "strict", 1)[0]
    base["Random Forest (main-4)"] = rf_scores_for(st, by, oth, "main4", 1)[0]
    if X is not None:
        base["CodeBERT (main-4)"] = cb_scores_for(rows, X, "main4")

    # ---- Test A: same era
    era = [r for r in hacks if r["date"][:4] in ("2022", "2023")]
    rest = [r for r in hacks if r["date"][:4] not in ("2022", "2023")]
    pool_era = [r for r in pool_eval if r["year"] in ("2022", "2023")]
    if len(era) < 10 or len(pool_era) < 100:
        print(f"\nTEST A skipped: only {len(era)} hacks / {len(pool_era)} ordinary contracts from 2022-23")
    else:
        print(f"\nTEST A - SAME ERA: train on {len(rest)} hacks outside 2022-23, test on {len(era)} hacks from 2022-23 "
              f"vs {len(pool_era):,} ordinary contracts from 2022-23")
        m = train_lr(rest, nearest_by_size(rest, pool_train, K_NEG), F, FEATS)
        s = score_dict(m, era + pool_era, F, FEATS)
        report("DeFi-LR (ours)", s, era, pool_era, rng, out, "A same era")
        for n, b in base.items():
            report(n, b, era, pool_era, rng, out, "A same era")

        perms = tn.make_perms(config.MINHASH_PERMUTATIONS, config.RANDOM_SEED)
        sig = lambda code: tn.minhash(tn.shingle_hashes(tn.abstract_tokens(tn.tokens(code)), config.SHINGLE_SIZE), perms)
        T = np.array([sig(r["code"]) for r in rest])
        era_far = [r for r in era if float((T == sig(r["code"])).mean(axis=1).max()) < 0.5]
        print(f"\n  ... keeping only the {len(era_far)} test hacks with similarity < 0.5 to every training hack:")
        report("DeFi-LR (ours)", s, era_far, pool_era, rng, out, "A same era, far")
        report("DeFi words", base["DeFi words"], era_far, pool_era, rng, out, "A same era, far")
        if "Random Forest (strict)" in base:
            report("Random Forest (strict)", base["Random Forest (strict)"], era_far, pool_era, rng, out, "A same era, far")

    # ---- Test B: 2025-26 hacks vs 2022-only and 2023-only ordinary contracts
    train_h = [r for r in hacks if r["date"] <= TRAIN_END]
    test_h = [r for r in hacks if r["date"] > TRAIN_END]
    negs = nearest_by_size(train_h, pool_train, K_NEG)
    model = train_lr(train_h, negs, F, FEATS)
    s19 = score_dict(model, test_h + pool_eval, F, FEATS)
    print(f"\nTEST B - step-19 model, {len(test_h)} hacks from 2025-26, against ordinary contracts of one year only:")
    for yr in ("2022", "2023"):
        pool_y = [r for r in pool_eval if r["year"] == yr]
        print(f"  ordinary from {yr} only ({len(pool_y):,} contracts):")
        report("DeFi-LR (ours)", s19, test_h, pool_y, rng, out, f"B vs {yr} only")
        report("DeFi words", base["DeFi words"], test_h, pool_y, rng, out, f"B vs {yr} only")

    # ---- Test C: permutation p-value
    real = np.mean([v for v, _ in matched_per_hack(test_h, pool_eval, lambda r: s19[key(r)], "nn50")])
    print(f"\nTEST C - {N_PERM} models trained on SHUFFLED labels (this takes a few minutes)...")
    null = []
    for i in range(N_PERM):
        mm = train_lr(train_h, negs, F, FEATS, shuffle_rng=np.random.default_rng(5000 + i))
        sp = score_dict(mm, test_h + pool_eval, F, FEATS)
        null.append(np.mean([v for v, _ in matched_per_hack(test_h, pool_eval, lambda r: sp[key(r)], "nn50")]))
        if (i + 1) % 50 == 0:
            print(f"  {i + 1} / {N_PERM}")
    null = np.array(null)
    p = (1 + np.sum(null >= real)) / (1 + N_PERM)
    print(f"  real model {real:.3f}; shuffled models mean {null.mean():.3f}, 95th percentile "
          f"{np.percentile(null, 95):.3f}, max {null.max():.3f}  ->  permutation p = {p:.4f}")
    out.append({"test": "C permutation", "method": "DeFi-LR (ours)", "n_hacks": len(test_h), "size_matched": round(real, 4),
                "sm_lo": round(float(np.percentile(null, 95)), 4), "sm_hi": round(float(null.max()), 4),
                "size_defi_matched": round(p, 4), "sdm_lo": "", "sdm_hi": ""})

    with (config.DATA / "results" / "age_checks.csv").open("w", newline="") as fh:
        wr = csv.DictWriter(fh, fieldnames=list(out[0]))
        wr.writeheader()
        wr.writerows(out)
    print("\nSaved data/results/age_checks.csv  (for the permutation row: sm_lo = 95th percentile of shuffled, "
          "sm_hi = max of shuffled, size_defi_matched column = p-value)")


if __name__ == "__main__":
    main()
