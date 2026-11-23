"""Choose and download the right Solidity compiler (solc) for a contract.

The version comes from the contract's `pragma solidity ...` lines. We try the
newest compiler that satisfies every pragma in the file; if that fails to
compile, the caller can ask for a fallback in the oldest allowed minor
series (e.g. 0.4.x instead of 0.5.x for ">=0.4.22 <0.6.0").
"""
import json
import os
import re
import stat
import urllib.request
from pathlib import Path

# Official compiler builds; the GitHub repository is an exact mirror, used if
# the main site refuses the request.
BIN_URLS = ["https://binaries.soliditylang.org/linux-amd64",
            "https://raw.githubusercontent.com/ethereum/solc-bin/gh-pages/linux-amd64",
            "https://github.com/ethereum/solc-bin/raw/gh-pages/linux-amd64"]
HEADERS = {"User-Agent": "Mozilla/5.0 (research script; smart-contract benchmark)"}
CACHE = Path(os.environ.get("SOLC_CACHE", "/content/solc-bin" if Path("/content").exists()
                            else Path.home() / ".solc-bin"))

PRAGMA_RE = re.compile(r"pragma\s+solidity\s+([^;]+);")
TERM_RE = re.compile(r"(\^|~|>=|<=|>|<|=)?\s*v?(\d+)(?:\.(\d+|x|\*))?(?:\.(\d+|x|\*))?")


def vtuple(v):
    return tuple(int(x) for x in v.split("."))


def _parse_term(term):
    """Turn one comparator like '^0.4.18' into a test function."""
    m = TERM_RE.fullmatch(term.strip())
    if not m:
        return None
    op, maj, mi, pa = m.groups()
    wild_minor = mi in (None, "x", "*")
    wild_patch = pa in (None, "x", "*")
    maj = int(maj)
    mi = 0 if wild_minor else int(mi)
    pa = 0 if wild_patch else int(pa)
    v = (maj, mi, pa)
    if op == "^":
        # ^0.y.z allows patch updates within 0.y; ^x.y.z (x>0) allows minor updates.
        upper = (maj, mi + 1, 0) if maj == 0 else (maj + 1, 0, 0)
        return lambda t: v <= t < upper
    if op == "~":
        upper = (maj, mi + 1, 0) if not wild_minor else (maj + 1, 0, 0)
        return lambda t: v <= t < upper
    if op in (None, "="):
        if wild_minor:
            return lambda t: t[0] == maj
        if wild_patch:
            return lambda t: t[:2] == (maj, mi)
        return lambda t: t == v
    return {">=": lambda t: t >= v, "<=": lambda t: t <= v,
            ">": lambda t: t > v, "<": lambda t: t < v}[op]


def parse_constraint(expr):
    """Return a test function for one pragma expression (supports ranges and ||)."""
    alternatives = []
    for alt in expr.split("||"):
        alt = alt.strip()
        hyphen = re.fullmatch(r"v?([\d.]+)\s+-\s+v?([\d.]+)", alt)
        if hyphen:
            lo, hi = vtuple(hyphen.group(1)), vtuple(hyphen.group(2))
            alternatives.append(lambda t, lo=lo, hi=hi: lo <= t <= hi)
            continue
        alt = re.sub(r"(>=|<=|>|<|=|\^|~)\s+", r"\1", alt)   # ">= 0.4.22" -> ">=0.4.22"
        # Find each comparator even without spaces between them (">=0.4.0<0.6.0").
        toks = re.findall(r"(?:\^|~|>=|<=|>|<|=)?v?\d+(?:\.(?:\d+|x|\*)){0,2}", alt)
        tests = [_parse_term(tok) for tok in toks]
        tests = [t for t in tests if t]
        if tests:
            alternatives.append(lambda t, tests=tests: all(f(t) for f in tests))
    if not alternatives:
        return None
    return lambda t: any(f(t) for f in alternatives)


def pragmas(source):
    # Quotes are allowed in old pragmas: pragma solidity "0.4.20";
    return [p.strip().replace('"', "").replace("'", "") for p in PRAGMA_RE.findall(source)]


def candidate_versions(source, available):
    """Versions allowed by every pragma, newest first, plus a fallback list
    from the oldest allowed minor series. Returns (versions, reason)."""
    exprs = pragmas(source)
    avail = sorted(available, key=vtuple)
    tests = [parse_constraint(e) for e in exprs]
    tests = [t for t in tests if t]
    if not tests:
        # No pragma, or one we cannot read: these are almost always very old
        # (2016-2017) contracts, so try 0.4.x compilers rather than the newest.
        old = [v for v in ("0.4.26", "0.4.11") if v in available]
        return old, ("ok" if old else "no_pragma")
    ok = [v for v in avail if all(t(vtuple(v)) for t in tests)]
    if not ok:
        # Pragmas conflict (common in badly flattened files): satisfy the first one.
        first = parse_constraint(exprs[0])
        ok = [v for v in avail if first and first(vtuple(v))]
        if not ok:
            return [], "no_matching_compiler"
    newest = ok[-1]
    oldest_minor = vtuple(ok[0])[:2]
    fallback = [v for v in ok if vtuple(v)[:2] == oldest_minor][-1]
    out = [newest] + ([fallback] if fallback != newest else [])
    return out, "ok"


_LIST = None


def _download(name, dest):
    """Fetch BIN_URLS[i]/name into dest, trying each mirror in turn."""
    errors = []
    for base in BIN_URLS:
        try:
            req = urllib.request.Request(f"{base}/{name}", headers=HEADERS)
            with urllib.request.urlopen(req, timeout=120) as r:
                data = r.read()
            if not data:
                raise OSError("empty download")
            dest.write_bytes(data)
            return
        except OSError as e:          # HTTPError and URLError are OSErrors
            errors.append(f"{base}: {e}")
    raise OSError("Could not download " + name + ":\n  " + "\n  ".join(errors))


def available_versions():
    global _LIST
    if _LIST is None:
        CACHE.mkdir(parents=True, exist_ok=True)
        cached = CACHE / "list.json"
        if not cached.exists():
            _download("list.json", cached)
        _LIST = json.loads(cached.read_text())["releases"]
    return _LIST


def solc_path(version):
    """Download the compiler once and return its path."""
    releases = available_versions()
    target = CACHE / f"solc-{version}"
    if not target.exists():
        tmp = target.parent / (target.name + ".part")   # not with_suffix: "0.8.19" has dots
        _download(releases[version], tmp)
        tmp.chmod(tmp.stat().st_mode | stat.S_IEXEC)
        tmp.rename(target)
    return str(target)
