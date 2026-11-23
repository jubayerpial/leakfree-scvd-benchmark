"""Step 6: run Slither on every contract to get (weak) vulnerability labels.

Run:  python step6_slither.py --split eth_train eth_val      # start here
      python step6_slither.py --split eth_test_time
      python step6_slither.py --split bsc_test
      python step6_slither.py --split eth_train --limit 50     # quick trial
      python step6_slither.py --split eth_train eth_val --retry-failed
Install first (Colab):  pip install -q slither-analyzer
Needs ETHERSCAN_API_KEY set (used for contracts made of several files).

How each contract is compiled
1. Single-file contracts: the compiler version is read from the
   `pragma solidity` lines (newest allowed, then an older series if that
   fails to compile).
2. Contracts that import other files (Sanctuary keeps only the main file), or
   that still fail to compile: the complete verified file set and the exact
   compiler version are fetched from Etherscan (cached in data/sources/).
Each Slither run has a time limit. Safe to stop and re-run: finished
contracts are skipped; --retry-failed also re-runs compile failures.

Output: data/slither_results.jsonl, one line per contract:
  {"address", "chain", "split", "status", "solc", "source", "seconds", "findings": [...]}
  status: ok / compile_error / timeout / missing_imports / no_pragma /
          no_matching_compiler / error
"""
import argparse
import csv
import json
import os
import re
import shutil
import subprocess
import tempfile
import threading
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path, PurePosixPath

try:
    from tqdm import tqdm
except ImportError:
    def tqdm(x, **_):
        return x

import config
import solcver
import textnorm

SLITHER_CMD = os.environ.get("SLITHER_CMD", "slither")
TIMEOUT = int(os.environ.get("SLITHER_TIMEOUT", "180"))   # seconds per contract
OUT = config.DATA / "slither_results.jsonl"
SOURCES = config.DATA / "sources"
_lock = threading.Lock()
_solc_lock = threading.Lock()
_api = None
_api_lock = threading.Lock()

ALWAYS_RETRY = {"no_pragma"}
RETRY_IF_ASKED = {"error", "compile_error", "missing_imports", "multi_file", "no_matching_compiler"}
IMPORT_RE = re.compile(r"^\s*import\s", re.M)
VERSION_RE = re.compile(r"v?(\d+\.\d+\.\d+)")


def key(r):
    # The same address can exist on both chains, so identify by chain + address.
    return (r["chain"], r["address"])


def load_done(retry_failed):
    latest = {}
    if OUT.exists():
        with OUT.open() as f:
            for line in f:
                try:
                    rec = json.loads(line)
                    latest[key(rec)] = rec["status"]
                except (ValueError, KeyError):
                    pass   # half-written last line after a crash
    retry = ALWAYS_RETRY | (RETRY_IF_ASKED if retry_failed else set())
    return {k for k, s in latest.items() if s not in retry}


def compact(det):
    """Keep only what is needed for labels: detector name, impact,
    confidence and the functions/lines involved."""
    funcs, lines = [], []
    for el in det.get("elements", []):
        if el.get("type") == "function":
            funcs.append(el.get("name"))
        sm = el.get("source_mapping") or {}
        if sm.get("lines"):
            lines.append([min(sm["lines"]), max(sm["lines"])])
    return {"check": det.get("check"), "impact": det.get("impact"),
            "confidence": det.get("confidence"),
            "functions": sorted(set(f for f in funcs if f))[:10], "lines": lines[:10]}


def short_error(text):
    """The compiler's own error line (e.g. 'Error: Expected ...') plus the end."""
    text = text or ""
    first = next((ln.strip() for ln in text.splitlines()
                  if re.search(r"(Error|error):", ln) and "Traceback" not in ln), "")
    return (first[:300] + " || " + text[-300:]) if first else text[-500:]


def run_slither(target, solc, workdir, remaps=None):
    out_json = Path(workdir) / "slither-out.json"
    if out_json.exists():
        out_json.unlink()
    cmd = [SLITHER_CMD, str(target), "--solc", solc, "--json", str(out_json),
           "--disable-color", "--solc-disable-warnings"]
    if remaps:
        cmd += ["--solc-remaps", " ".join(remaps)]
    try:
        p = subprocess.run(cmd, capture_output=True, text=True, timeout=TIMEOUT, cwd=workdir)
    except subprocess.TimeoutExpired:
        return "timeout", None, ""
    data = None
    if out_json.exists():
        try:
            data = json.loads(out_json.read_text())
        except ValueError:
            data = None
    if data and data.get("success"):
        dets = (data.get("results") or {}).get("detectors") or []
        return "ok", [compact(d) for d in dets], ""
    text = (str(data.get("error")) if data and data.get("error") else "") + "\n" + (p.stderr or "") + (p.stdout or "")
    compile_fail = any(w in text for w in ("InvalidCompilation", "Error:", "ParserError",
                                           "TypeError", "DeclarationError", "SyntaxError")) \
        or "compil" in text.lower()
    return ("compile_error" if compile_fail else "error"), None, short_error(text)


# ---- Etherscan: complete verified sources ------------------------------------
def api():
    global _api
    with _api_lock:
        if _api is None:
            from etherscan import Etherscan
            _api = Etherscan()
        return _api


def parse_etherscan_source(info):
    """Return (files {path: content}, remappings, compiler version, contract name)."""
    raw = (info.get("SourceCode") or "").strip()
    name = info.get("ContractName") or "Main"
    m = VERSION_RE.match(info.get("CompilerVersion") or "")
    compiler = m.group(1) if m else ""
    remaps, files = [], {}
    if raw.startswith("{{") and raw.endswith("}}"):
        raw = raw[1:-1]
    if raw.startswith("{"):
        try:
            obj = json.loads(raw)
        except ValueError:
            obj = None
        if isinstance(obj, dict):
            srcs = obj.get("sources", obj)
            files = {k: (v.get("content", "") if isinstance(v, dict) else str(v)) for k, v in srcs.items()}
            remaps = (obj.get("settings") or {}).get("remappings") or []
    if not files and raw:
        files = {f"{name}.sol": raw}
    return files, remaps, compiler, name


def fetch_sources(chain, address):
    """Complete verified sources, cached on Drive so they are fetched once."""
    cache = SOURCES / chain / f"{address}.json"
    if cache.exists():
        try:
            return json.loads(cache.read_text())
        except ValueError:
            pass
    info = api().source_code(chain, address)
    if not info or not info.get("SourceCode"):
        return None
    files, remaps, compiler, name = parse_etherscan_source(info)
    rec = {"files": files, "remappings": remaps, "compiler": compiler, "name": name}
    cache.parent.mkdir(parents=True, exist_ok=True)
    cache.write_text(json.dumps(rec))
    return rec


def safe_relpath(p):
    """File names come from the internet: never let one escape the work folder."""
    parts = [x for x in PurePosixPath(p.replace("\\", "/")).parts if x not in ("/", "", ".", "..")]
    return str(PurePosixPath(*parts)) if parts else "Main.sol"


def main_file(files, name):
    pat = re.compile(rf"\b(contract|library)\s+{re.escape(name)}\b")
    hits = [k for k, v in files.items() if pat.search(v)]
    own = [k for k in hits if not k.startswith(("@", "node_modules", "lib/"))]
    return (own or hits or sorted(files))[0]


def try_etherscan(row, rec, available, tmp):
    try:
        src = fetch_sources(row["chain"], row["address"])
    except Exception as e:                         # API problems: record and move on
        rec.update(status="missing_imports", error=f"Etherscan: {e}"[:300])
        return False
    if not src or not src["files"]:
        rec.update(status="missing_imports", error="not verified on Etherscan")
        return False
    work = Path(tmp) / "multi"
    for k, content in src["files"].items():
        dest = work / safe_relpath(k)
        dest.parent.mkdir(parents=True, exist_ok=True)
        dest.write_text(content)
    mf = safe_relpath(main_file(src["files"], src["name"]))
    versions = [src["compiler"]] if src["compiler"] in available else \
        solcver.candidate_versions(textnorm.strip_comments((work / mf).read_text()), available)[0]
    for v in versions[:2]:
        with _solc_lock:
            solc = solcver.solc_path(v)
        status, findings, err = run_slither(mf, solc, work, src["remappings"])
        rec.update(status=status, solc=v, error=err, source="etherscan")
        if status == "ok":
            rec["findings"] = findings
            return True
        if status != "compile_error":
            return False
    return False


def process(row, available):
    start = time.time()
    rec = {"address": row["address"], "chain": row["chain"], "split": row["split"],
           "status": "", "solc": "", "source": "sanctuary", "seconds": 0, "findings": [], "error": ""}
    path = Path(row["path"])
    with tempfile.TemporaryDirectory() as tmp:
        if path.is_dir():
            try_etherscan(row, rec, available, tmp)
        else:
            raw = path.read_text(errors="ignore")
            src = textnorm.strip_comments(raw)
            if IMPORT_RE.search(src):
                # Sanctuary keeps only the main file; get the full set.
                try_etherscan(row, rec, available, tmp)
            else:
                versions, why = solcver.candidate_versions(src, available)
                if not versions:
                    rec["status"] = why
                sol = Path(tmp) / f"{row['address']}.sol"
                sol.write_text(raw)
                tried = set()
                for v in versions:
                    with _solc_lock:              # download each compiler only once
                        solc = solcver.solc_path(v)
                    tried.add(v)
                    status, findings, err = run_slither(sol.name, solc, tmp)
                    rec.update(status=status, solc=v, error=err)
                    if status == "ok":
                        rec["findings"] = findings
                        break
                    if status != "compile_error":
                        break
                if rec["status"] in ("compile_error", "no_matching_compiler", "no_pragma"):
                    # Last resort: the exact compiler the developer used.
                    before = {k: rec[k] for k in ("status", "solc", "error", "source")}
                    if not try_etherscan(row, rec, available, tmp) and rec["status"] == "missing_imports":
                        rec.update(before)   # Etherscan had nothing: keep the first failure
    rec["seconds"] = round(time.time() - start, 1)
    return rec


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--split", nargs="+", required=True,
                    help="eth_train eth_val eth_test_time bsc_test")
    ap.add_argument("--limit", type=int, default=None, help="only the first N (for a trial)")
    ap.add_argument("--workers", type=int, default=os.cpu_count() or 2)
    ap.add_argument("--retry-failed", action="store_true",
                    help="also re-run contracts that failed to compile before")
    args = ap.parse_args()

    if shutil.which(SLITHER_CMD) is None and not Path(SLITHER_CMD).exists():
        raise SystemExit("Slither is not installed. Run:  pip install -q slither-analyzer")
    if not config.ETHERSCAN_API_KEY:
        print("Warning: ETHERSCAN_API_KEY not set; multi-file contracts will be skipped.")

    with (config.DATA / "splits.csv").open() as f:
        rows = [r for r in csv.DictReader(f) if r["split"] in args.split]
    done = load_done(args.retry_failed)
    todo = [r for r in rows if key(r) not in done]
    n_done = len(rows) - len(todo)
    if args.limit:
        todo = todo[:args.limit]
    print(f"{len(rows):,} contracts in {args.split}; {n_done:,} already done; "
          f"running {len(todo):,} with {args.workers} workers")

    available = solcver.available_versions()
    counts = {}
    with OUT.open("a") as out, ThreadPoolExecutor(args.workers) as pool:
        futures = [pool.submit(process, r, available) for r in todo]
        for fut in tqdm(as_completed(futures), total=len(futures), unit="contract"):
            try:
                rec = fut.result()
            except Exception as e:            # never lose the whole run to one contract
                print(f"\nUnexpected error: {e}")
                continue
            label = rec["status"] + (" (via Etherscan)" if rec.get("source") == "etherscan" else "")
            counts[label] = counts.get(label, 0) + 1
            with _lock:
                out.write(json.dumps(rec) + "\n")
                out.flush()

    print("\nResults this run:")
    for k, v in sorted(counts.items(), key=lambda kv: -kv[1]):
        print(f"  {k:32s} {v:>7,}")
    print(f"Saved to {OUT}. Re-run the same command to continue if it stopped.")


if __name__ == "__main__":
    main()
