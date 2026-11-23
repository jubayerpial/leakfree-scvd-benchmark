"""Step 12: CodeBERT baseline (needs a GPU: Colab > Runtime > Change runtime type > T4 GPU).

Run:  python step12_codebert.py              # embeddings (resumable) + evaluation
      python step12_codebert.py --label timestamp
Needs: data/corpus.jsonl.gz (step 10). Uses microsoft/codebert-base.

How it works
1. Each contract is split into windows of 510 tokens. Up to 16 windows are
   taken, spread evenly over the whole file, so long contracts are covered
   from start to end (libraries and the contract's own code).
2. CodeBERT (frozen) turns each window into a vector (mean of token vectors);
   a contract is described by the mean and the maximum over its windows.
   These vectors are saved to data/emb/ in parts, so a disconnect loses
   at most one part.
3. A logistic regression (balanced classes) is trained on top, exactly with
   the same RANDOM / TIME / CHAIN / HACKS tests as step 11. Because the model
   is fixed, the uncertainty is given as a 95% bootstrap interval.
Output: data/results/codebert_<label>.csv and a summary.
"""
import argparse
import gzip
import json
import os
import time
from collections import defaultdict

import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import precision_recall_fscore_support, roc_auc_score
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

import config

EMB = config.DATA / "emb"
PART = 1000                     # contracts per saved part
WIN, MAX_WIN, BATCH = 510, 16, 32
RESULTS = config.DATA / "results"


def corpus():
    with gzip.open(config.DATA / "corpus.jsonl.gz", "rt") as f:
        for line in f:
            yield json.loads(line)


# ---- embeddings ---------------------------------------------------------------
class Embedder:
    def __init__(self):
        import torch
        from transformers import AutoModel, AutoTokenizer
        if not torch.cuda.is_available():
            raise SystemExit("No GPU. In Colab: Runtime > Change runtime type > T4 GPU, then run again.")
        self.torch = torch
        self.tok = AutoTokenizer.from_pretrained("microsoft/codebert-base")
        self.model = AutoModel.from_pretrained("microsoft/codebert-base").half().cuda().eval()

    def windows(self, code):
        ids = self.tok(code, add_special_tokens=False, truncation=False)["input_ids"] or [self.tok.unk_token_id]
        starts = list(range(0, len(ids), WIN))
        if len(starts) > MAX_WIN:   # spread evenly over the file
            starts = [starts[round(i * (len(starts) - 1) / (MAX_WIN - 1))] for i in range(MAX_WIN)]
        return [[self.tok.cls_token_id] + ids[s:s + WIN] + [self.tok.sep_token_id] for s in starts]

    def contracts(self, codes):
        torch = self.torch
        wins, owner = [], []
        for i, c in enumerate(codes):
            w = self.windows(c)
            wins += w
            owner += [i] * len(w)
        vecs = []
        with torch.no_grad():
            for b in range(0, len(wins), BATCH):
                chunk = wins[b:b + BATCH]
                L = max(map(len, chunk))
                ids = torch.full((len(chunk), L), self.tok.pad_token_id)
                mask = torch.zeros((len(chunk), L), dtype=torch.long)
                for j, w in enumerate(chunk):
                    ids[j, :len(w)] = torch.tensor(w)
                    mask[j, :len(w)] = 1
                ids, mask = ids.cuda(), mask.cuda()
                h = self.model(input_ids=ids, attention_mask=mask).last_hidden_state.float()
                m = mask.unsqueeze(-1).float()
                vecs.append(((h * m).sum(1) / m.sum(1)).cpu().numpy())
        vecs = np.concatenate(vecs)
        owner = np.array(owner)
        out = np.zeros((len(codes), 2 * vecs.shape[1]), dtype=np.float32)
        for i in range(len(codes)):
            v = vecs[owner == i]
            out[i] = np.r_[v.mean(0), v.max(0)]
        return out


def build_embeddings(make_embedder=Embedder):
    EMB.mkdir(parents=True, exist_ok=True)
    rows = list(corpus())
    n_parts = (len(rows) + PART - 1) // PART
    todo = [p for p in range(n_parts) if not (EMB / f"part_{p:03d}.npy").exists()]
    print(f"{len(rows):,} contracts in {n_parts} parts; {n_parts - len(todo)} parts already done")
    if todo:
        emb = make_embedder()
        for p in todo:
            t0 = time.time()
            part = rows[p * PART:(p + 1) * PART]
            X = emb.contracts([r["code"] for r in part])
            np.save(EMB / f"part_{p:03d}.npy", X)
            print(f"  part {p + 1}/{n_parts} saved ({time.time() - t0:.0f}s)", flush=True)
    X = np.concatenate([np.load(EMB / f"part_{p:03d}.npy") for p in range(n_parts)])
    return rows, X


# ---- evaluation (same tests as step 11) ---------------------------------------
def best_threshold(y, p):
    best_t, best_f1 = 0.5, -1
    for t in np.unique(np.round(p, 3)):
        f1 = precision_recall_fscore_support(y, p >= t, average="binary", zero_division=0)[2]
        if f1 > best_f1:
            best_t, best_f1 = t, f1
    return best_t


def boot_auc(y, s, n=1000, seed=0):
    rng = np.random.default_rng(seed)
    y, s = np.asarray(y), np.asarray(s)
    vals = []
    for _ in range(n):
        i = rng.integers(0, len(y), len(y))
        if len(set(y[i])) == 2:
            vals.append(roc_auc_score(y[i], s[i]))
    return np.percentile(vals, [2.5, 97.5]) if vals else (float("nan"), float("nan"))


def evaluate(rows, X, label):
    y = np.array([r[label] for r in rows])
    idx = defaultdict(list)
    for i, r in enumerate(rows):
        idx[r["split"]].append(i)
        if r["chain"] == "ethereum" and r["random_split"]:
            idx["rand_" + r["random_split"]].append(i)

    def model(train, val):
        clf = make_pipeline(StandardScaler(), LogisticRegression(C=0.1, class_weight="balanced", max_iter=3000))
        clf.fit(X[train], y[train])
        score = lambda ii: clf.predict_proba(X[ii])[:, 1]
        return score, best_threshold(y[val], score(val))

    out = []

    def report(name, ii, score, t):
        s = score(ii)
        pr, rc, f1, _ = precision_recall_fscore_support(y[ii], s >= t, average="binary", zero_division=0)
        lo, hi = boot_auc(y[ii], s)
        out.append({"test": name, "n": len(ii), "positives": int(y[ii].sum()), "precision": pr, "recall": rc,
                    "f1": f1, "roc_auc": roc_auc_score(y[ii], s), "auc_lo": lo, "auc_hi": hi})

    score, t = model(idx["rand_eth_train"], idx["rand_eth_val"])
    report("RANDOM eth (shuffled)", idx["rand_eth_test_random"], score, t)
    score, t = model(idx["eth_train"], idx["eth_val"])
    test = idx["eth_test_time"]
    report("TIME eth 2022", [i for i in test if rows[i]["year"] == "2022"], score, t)
    report("TIME eth 2023", [i for i in test if rows[i]["year"] == "2023"], score, t)
    report("CHAIN bsc (all)", idx["bsc_test"], score, t)
    for chain, base in (("ethereum", "eth_test_time"), ("bsc", "bsc_test")):
        h = [i for i in idx["exploit"] if rows[i]["chain"] == chain]
        if not h:
            continue
        o = idx[base]
        yy = np.r_[np.ones(len(h)), np.zeros(len(o))]
        ss = np.r_[score(h), score(o)]
        lo, hi = boot_auc(yy, ss)
        out.append({"test": f"HACKS {chain[:3]}", "n": len(yy), "positives": len(h),
                    "roc_auc": roc_auc_score(yy, ss), "auc_lo": lo, "auc_hi": hi,
                    "hacks_flagged": float(np.mean(score(h) >= t)), "ordinary_flagged": float(np.mean(score(o) >= t))})
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--label", default="main4", choices=["main4", "timestamp", "loose", "strict"])
    args = ap.parse_args()
    make = Embedder
    if os.environ.get("FAKE_EMBED"):          # offline testing only
        from test_fake_embed import FakeEmbedder as make
    rows, X = build_embeddings(make)
    out = evaluate(rows, X, args.label)

    RESULTS.mkdir(exist_ok=True)
    keys = ["test", "n", "positives", "precision", "recall", "f1", "roc_auc", "auc_lo", "auc_hi",
            "hacks_flagged", "ordinary_flagged"]
    path = RESULTS / f"codebert_{args.label}.csv"
    with path.open("w") as f:
        f.write(",".join(keys) + "\n")
        for r in out:
            f.write(",".join(str(round(r[k], 4)) if isinstance(r.get(k), float) else str(r.get(k, "")) for k in keys) + "\n")
    print(f"\nCodeBERT (frozen) + logistic regression, label '{args.label}' (95% bootstrap interval):")
    for r in out:
        extra = (f"   hacks flagged {100 * r['hacks_flagged']:.0f}% vs ordinary {100 * r['ordinary_flagged']:.0f}%"
                 if "hacks_flagged" in r else f"   F1 {r['f1']:.3f}")
        print(f"  {r['test']:22s} ROC-AUC {r['roc_auc']:.3f} [{r['auc_lo']:.3f}-{r['auc_hi']:.3f}]{extra}")
    print(f"\nSaved {path}")


if __name__ == "__main__":
    main()
