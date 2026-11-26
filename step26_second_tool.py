"""
Step 26 - A second analysis tool (answers "labels come from Slither only")

Tool: Semgrep with the Decurity smart-contract rules (42 Solidity security rules written from
real DeFi exploits; https://github.com/Decurity/semgrep-smart-contracts). Semgrep reads source
code directly (no compiler), so it runs on every contract of the corpus and on the exploits.

Three questions:
  A. How well do the two tools agree? (positive rates, Cohen's kappa, reentrancy overlap)
  B. Is Part A's finding specific to Slither? Random Forest and CodeBERT are retrained on SEMGREP
     labels and evaluated on Semgrep labels (benchmark) and on real exploits (size-matched),
     exactly as step 17 does for the Slither label rules.
  C. Do exploit-derived rules work as a detector? The number of Semgrep findings is used as a
     score and compared with DeFi-LR on the 2025-26 exploits (same model and pools as step 19).
     Caution: some rules were written after specific incidents, so this test favours Semgrep.

Run in Colab (first time):
    !pip install -q semgrep
    !git clone --depth 1 https://github.com/Decurity/semgrep-smart-contracts
    !python -u step26_second_tool.py --limit 100     # quick trial
    !python -u step26_second_tool.py                 # full run; repeat after a disconnect
Semgrep reads the ORIGINAL source files (Etherscan copies in data/sources), not the normalised corpus
code. Each unique file is scanned once; results are saved after every batch in
data/semgrep_files.jsonl, so runs resume and the trial's work is reused. --rescan starts again.
Every contract is scanned from its complete Etherscan copy; copies not yet in data/sources are
downloaded first (needs ETHERSCAN_API_KEY; cached, resumable).
Writes: data/results/second_tool.csv
"""
import argparse
import csv
import gzip
import hashlib
import json
import os
import shutil
import subprocess
import tempfile
import time
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np
from sklearn.metrics import cohen_kappa_score, roc_auc_score

import config
from step14_exploit_analysis import load_corpus
from step15_trivial_baselines import boot_ci, size_and_defi
from step16_robustness_bsc import matched_per_hack
from step17_labels_sensitivity import build_models, cb_scores_for, rf_scores_for
from step19_defi_model import K_NEG, incident_boot, key, load_features, matrix, nearest_by_size
from step23_rolling_generic import fit_with_cv, lr_l2

RULES = Path("semgrep-smart-contracts") / "solidity" / "security"
FINDINGS = config.DATA / "semgrep_findings.jsonl.gz"
SEEDS = 3
GROUPS = {"reentrancy": ("reentrancy",),
          "access control": ("access-control", "transferownership", "selfdestruct", "unrestricted",
                             "missing-access", "msg-sender", "tx-origin", "onlyowner"),
          "oracle / price": ("oracle", "price", "spot", "getreserves", "balanceof")}


def group_of(rule):
    r = rule.lower()
    for g, words in GROUPS.items():
        if any(w in r for w in words):
            return g
    return "other"


# ---- A. run Semgrep ---------------------------------------------------------------------
# Semgrep must read the ORIGINAL source files: the corpus "code" field is normalised for
# duplicate detection (tokens separated by spaces, so "==" becomes "= ="), which is not valid
# Solidity. Each unique source file (by content hash) is scanned once - library files shared by
# many contracts are not rescanned - and results are appended to a cache after every batch, so
# the scan resumes after a disconnect.
FILECACHE = config.DATA / "semgrep_files.jsonl"
BATCH = 300


def contract_files(r, paths):
    """Original source files of one contract {name: text}: the complete verified Etherscan copy."""
    cached = config.DATA / "sources" / r["chain"] / f"{r['address']}.json"
    if cached.exists():
        try:
            files = json.loads(cached.read_text())["files"]
            if files:
                return files
        except (ValueError, KeyError):
            pass
    # No fall-back to the Sanctuary copy: in the paper's run every contract was scanned from its
    # complete Etherscan copy (downloaded below when missing), so a re-run scans the same files.
    return {}


def read_cache():
    done = {}
    if FILECACHE.exists():
        for line in FILECACHE.open():
            try:
                d = json.loads(line)
                done[d["h"]] = d
            except ValueError:
                pass            # a line cut off by a disconnect
    return done


def error_info(e):
    t = e.get("type", "")
    if isinstance(t, list):
        t = t[0] if t else ""
    return str(t), e.get("level", "")


def scan_files(todo, rules):
    hashes = sorted(todo)
    jobs = str(max(1, os.cpu_count() or 1))
    t0, n_done = time.time(), 0
    with FILECACHE.open("a") as log:
        for b in range(0, len(hashes), BATCH):
            chunk = hashes[b:b + BATCH]
            tmp = Path(tempfile.mkdtemp(prefix="semgrep_src_"))
            for h in chunk:
                (tmp / f"{h}.sol").write_text(todo[h])
            out = tmp / "out.json"
            cmd = ["semgrep", "scan", "--config", str(rules), "--json", "--metrics=off", "--quiet",
                   "--no-git-ignore", "--timeout", "10", "--timeout-threshold", "3",
                   "--max-target-bytes", "2000000", "--jobs", jobs, "-o", str(out), str(tmp)]
            subprocess.run(cmd, check=False)
            if not out.exists():
                print(f"   batch {b // BATCH + 1}: Semgrep gave no output - it will be retried next run")
                shutil.rmtree(tmp, ignore_errors=True)
                continue
            data = json.loads(out.read_text())
            found, errs = defaultdict(list), {}
            for res in data.get("results", []):
                found[Path(res["path"]).stem].append(res["check_id"].split(".")[-1])
            for e in data.get("errors", []):
                if e.get("path"):
                    h = Path(e["path"]).stem
                    t, lvl = error_info(e)
                    if h not in errs or lvl == "error":
                        errs[h] = (t, lvl)
            for h in chunk:
                t, lvl = errs.get(h, ("", ""))
                log.write(json.dumps({"h": h, "rules": found.get(h, []), "err": t, "fatal": lvl == "error"}) + "\n")
            log.flush()
            shutil.rmtree(tmp, ignore_errors=True)
            n_done += len(chunk)
            el = time.time() - t0
            eta = el / n_done * (len(hashes) - n_done)
            print(f"   scanned {n_done:,} of {len(hashes):,} files | {el / 60:.0f} min so far, "
                  f"about {eta / 60:.0f} min left", flush=True)


def rules_version(rules):
    p = subprocess.run(["git", "-C", str(rules.parents[1]), "rev-parse", "HEAD"], capture_output=True, text=True)
    return p.stdout.strip()[:12] if p.returncode == 0 else "unknown"


def fetch_missing(rows, per, paths):
    """Contracts without a cached Etherscan copy: download the verified
    source from Etherscan (free source-code endpoint, all chains). Cached on Drive, so a
    disconnect loses nothing: run the same command again."""
    import step6_slither as s6
    need = [r for r in rows if not per[key(r)]]
    print(f"Downloading verified source from Etherscan for {len(need):,} contracts "
          f"(cached in data/sources; resumes after a disconnect)...", flush=True)
    t0, got, none = time.time(), 0, 0
    for i, r in enumerate(need, 1):
        try:
            rec = s6.fetch_sources(r["chain"], r["address"])
        except SystemExit:
            raise
        except Exception as e:                       # network hiccup: skip, retried next run
            rec = None
            print(f"   {r['address']}: {e}")
        got += bool(rec)
        none += not rec
        if i % 250 == 0 or i == len(need):
            el = time.time() - t0
            print(f"   {i:,} of {len(need):,} | found {got:,}, not found {none:,} | {el / 60:.0f} min so far, "
                  f"about {el / i * (len(need) - i) / 60:.0f} min left", flush=True)


def load_or_scan(rows, rescan, limit, fetch=True):
    if not RULES.exists():
        raise SystemExit("Rules not found. Run:  !git clone --depth 1 https://github.com/Decurity/semgrep-smart-contracts")
    if shutil.which("semgrep") is None:
        raise SystemExit("Semgrep not installed. Run:  !pip install -q semgrep")
    if rescan and FILECACHE.exists():
        FILECACHE.unlink()
    print(f"Decurity rules version {rules_version(RULES)}; {len(list(RULES.glob('*.yaml')))} rule files")
    paths = {(r["chain"], r["address"]): r.get("path", "") for r in csv.DictReader((config.DATA / "splits.csv").open())}
    print("Reading the original source files...", flush=True)
    per, texts, missing = {}, {}, 0
    for r in rows:
        hs = []
        files = contract_files(r, paths)
        for name in sorted(files):
            t = files[name]
            if t and t.strip():
                h = hashlib.sha1(t.encode("utf-8", "ignore")).hexdigest()[:20]
                texts.setdefault(h, t)
                hs.append(h)
        missing += not hs
        per[key(r)] = hs
    by_split = Counter(r["split"] for r in rows if not per[key(r)])
    if by_split:
        print(f"No source on this machine, per split: {dict(by_split)}")
    if missing and fetch:
        fetch_missing(rows, per, paths)
        return load_or_scan(rows, False, limit, fetch=False)
    done = read_cache()
    todo = {h: t for h, t in texts.items() if h not in done}
    print(f"{len(rows):,} contracts -> {len(texts):,} unique source files; {len(texts) - len(todo):,} already "
          f"scanned, {len(todo):,} to scan; no source for {missing:,} contracts", flush=True)
    if todo:
        print("Running Semgrep (the slow part; progress is saved after every batch)...", flush=True)
        scan_files(todo, RULES)
        done = read_cache()
    found, failed, errs, unscanned = {}, set(), Counter(), 0
    for k, hs in per.items():
        rl, bad = [], not hs
        for h in hs:
            d = done.get(h)
            if d is None:
                unscanned += 1
                continue
            rl += d["rules"]
            if d.get("err"):
                errs[(d["err"], "error" if d.get("fatal") else "warning")] += 1
            bad = bad or d.get("fatal", False)
        found[k] = rl
        if bad:
            failed.add(k)
    print(f"Semgrep messages per file: {dict(errs.most_common(6))}")
    if unscanned:
        print(f"!! {unscanned:,} files not scanned yet (a batch failed): run the same command again")
    if not limit and not unscanned:
        with gzip.open(FINDINGS, "wt") as fh:
            for r in rows:
                k = key(r)
                fh.write(json.dumps({"split": k[0], "chain": k[1], "address": k[2], "rules": found[k],
                                     "parse_error": k in failed}) + "\n")
    return found, failed


# ---- main ------------------------------------------------------------------------------
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--rescan", action="store_true")
    ap.add_argument("--limit", type=int, default=0, help="trial run on this many contracts per split")
    args = ap.parse_args()

    types = {(r["chain"], r["address"]): r for r in csv.DictReader((config.DATA / "exploit_types.csv").open())}
    slither = {}
    for r in csv.DictReader((config.DATA / "labels.csv").open()):
        slither[(r["chain"], r["address"])] = r
    rows = load_corpus()
    if args.limit:
        per = defaultdict(list)
        for r in rows:
            per[r["split"]].append(r)
        rows = [r for s in per.values() for r in s[:args.limit]]
        print(f"TRIAL: {len(rows):,} contracts")
    size_and_defi(rows)
    found, failed = load_or_scan(rows, args.rescan, args.limit)

    for r in rows:
        rules = found.get(key(r), [])
        r["sg_n"] = len(rules)
        r["semgrep"] = int(bool(rules))
        for g in GROUPS:
            r["sg_" + g] = int(any(group_of(x) == g for x in rules))
    out = []
    eth = [r for r in rows if r["split"] == "eth_test_time"]
    bsc = [r for r in rows if r["split"] == "bsc_test"]
    bench = [r for r in rows if r["split"] != "exploit"]

    # ---- A. agreement ---------------------------------------------------------------------
    print(f"\nA. Semgrep findings (a file Semgrep could not parse in {len(failed):,} contracts)")
    cnt = Counter(x for r in rows for x in found.get(key(r), []))
    for rule, n in cnt.most_common(12):
        print(f"   {n:6,}  {rule}  [{group_of(rule)}]")
    for name, grp in (("ETH train", [r for r in rows if r["split"] == "eth_train"]), ("ETH test", eth), ("BSC", bsc),
                      ("exploits", [r for r in rows if r["split"] == "exploit"])):
        if grp:
            rate = np.mean([r["semgrep"] for r in grp])
            print(f"   positive rate {name:10s} {rate:6.1%}")
            out.append(["A", f"positive rate {name}", round(rate, 4), "", "", ""])
    s_main = [int(slither.get((r["chain"], r["address"]), {}).get("main4", 0) or 0) for r in bench]
    s_reen = [int(slither.get((r["chain"], r["address"]), {}).get("reentrancy", 0) or 0) for r in bench]
    g_any = [r["semgrep"] for r in bench]
    g_reen = [r["sg_reentrancy"] for r in bench]
    k1, k2 = cohen_kappa_score(s_main, g_any), cohen_kappa_score(s_reen, g_reen)
    both = sum(a and b for a, b in zip(s_reen, g_reen))
    print(f"   agreement with Slither: kappa(main-4, any Semgrep) = {k1:.2f}; kappa(reentrancy) = {k2:.2f}; "
          f"reentrancy flagged by both {both:,} of {sum(s_reen):,} Slither / {sum(g_reen):,} Semgrep")
    out += [["A", "kappa main-4 vs any Semgrep", round(k1, 3), "", "", ""],
            ["A", "kappa reentrancy", round(k2, 3), "", "", ""],
            ["A", "reentrancy both / Slither / Semgrep", both, sum(s_reen), sum(g_reen), ""]]

    hacks = []
    for r in rows:
        t = types.get((r["chain"], r["address"])) if r["split"] == "exploit" else None
        if t and t["type"] != "EXCLUDE" and t.get("seen_in_training") != "1":
            r["incident"], r["date"] = t["incident"] or r["address"], t["date"]
            hacks.append(r)
    ordinary = eth + bsc
    rng = np.random.default_rng(config.RANDOM_SEED)

    # ---- B. detectors trained on Semgrep labels ----------------------------------------------
    print("\nB. Detectors trained on Semgrep labels (as step 17 does for Slither label rules)")
    st, by, others, X = build_models(rows)
    for label in ["semgrep", "sg_reentrancy", "sg_access control", "sg_oracle / price"]:
        ntr = sum(r[label] for r in by["eth_train"])
        if ntr < 30 or not 0 < sum(r[label] for r in eth) < len(eth):
            print(f"   {label}: too few positives ({ntr} in training) - skipped")
            continue
        rf = rf_scores_for(st, by, others, label, SEEDS)
        sc = {"Random Forest": lambda r, rf=rf: np.mean([d[key(r)] for d in rf])}
        if X is not None:
            cb = cb_scores_for(rows, X, label)
            sc["CodeBERT"] = lambda r, cb=cb: cb[key(r)]
        for m, f in sc.items():
            te = roc_auc_score([r[label] for r in eth], [f(r) for r in eth])
            tb = roc_auc_score([r[label] for r in bsc], [f(r) for r in bsc]) if 0 < sum(r[label] for r in bsc) < len(bsc) else float("nan")
            na, nlo, nhi = boot_ci(matched_per_hack(hacks, ordinary, f, "nn50"), rng)
            print(f"   {label:18s} {m:14s} tool labels ETH {te:.3f} BSC {tb:.3f} | real exploits size-matched "
                  f"{na:.3f} [{nlo:.3f}-{nhi:.3f}]  (training positives {ntr:,})")
            out.append(["B", f"{label} | {m}", round(te, 3), round(tb, 3), round(na, 3), f"[{nlo:.3f}-{nhi:.3f}]"])

    # ---- C. Semgrep rules as a detector, against DeFi-LR on 2025-26 exploits ---------------------
    print("\nC. Exploit-derived Semgrep rules as a detector (2025-26 exploits, as step 19)")
    F = load_features()
    hk = [h for h in hacks if key(h) in F]
    ordF = [r for r in rows if r["split"] in ("eth_test_time", "bsc_test") and key(r) in F]   # step 19 order
    half = np.random.default_rng(config.RANDOM_SEED).random(len(ordF)) < 0.5
    g = np.random.default_rng(config.RANDOM_SEED)
    g.random(len(ordF))
    state = g.bit_generator.state
    fresh = np.random.default_rng()
    fresh.bit_generator.state = state
    pool_train = [r for r, h in zip(ordF, half) if h]
    pool_eval = [r for r, h in zip(ordF, half) if not h]
    train_h = [h for h in hk if h["date"] <= "2024-12-31"]
    test_h = [h for h in hk if h["date"] > "2024-12-31"]
    if len(train_h) >= 15 and test_h and len(pool_eval) >= 200:
        negs = nearest_by_size(train_h, pool_train, K_NEG)
        tr = train_h + negs
        y = np.array([1] * len(train_h) + [0] * len(negs))
        groups = [r["incident"] if i < len(train_h) else "neg_" + r["address"] for i, r in enumerate(tr)]
        model, _ = fit_with_cv(matrix(tr, F), y, groups, fresh, lr_l2, (0.01, 0.1, 1.0))
        ev = test_h + pool_eval
        s = dict(zip(map(key, ev), model.predict_proba(matrix(ev, F))[:, 1]))
        boot = np.random.default_rng(config.RANDOM_SEED + 3)
        per = {"DeFi-LR (ours)": matched_per_hack(test_h, pool_eval, lambda r: s[key(r)], "nn50"),
               "Semgrep findings": matched_per_hack(test_h, pool_eval, lambda r: r["sg_n"], "nn50"),
               "Semgrep oracle/price rules": matched_per_hack(test_h, pool_eval, lambda r: r["sg_oracle / price"], "nn50")}
        for m, p in per.items():
            a, lo, hi, _ = incident_boot(p, boot)
            caught = np.mean([v > 0.8 for v, _ in p])
            print(f"   {m:28s} size-matched AUC {a:.3f} [{lo:.3f}-{hi:.3f}]")
            out.append(["C", m, round(a, 3), round(lo, 3), round(hi, 3), ""])
        d, lo, hi, p = incident_boot(per["DeFi-LR (ours)"], boot, paired=per["Semgrep findings"])
        print(f"   DeFi-LR minus Semgrep findings: {d:+.3f} [{lo:+.3f}, {hi:+.3f}], p = {p:.4f}")
        out.append(["C", "DeFi-LR minus Semgrep findings", round(d, 3), round(lo, 3), round(hi, 3), f"{p:.4f}"])
    else:
        print("   skipped (not enough exploits or ordinary contracts in this run)")

    if not args.limit:
        res = config.DATA / "results"
        res.mkdir(exist_ok=True)
        with (res / "second_tool.csv").open("w", newline="") as fh:
            w = csv.writer(fh)
            w.writerow(["part", "item", "value_1", "value_2", "value_3", "note"])
            w.writerows(out)
        print(f"\nSaved {res / 'second_tool.csv'}")


if __name__ == "__main__":
    main()
