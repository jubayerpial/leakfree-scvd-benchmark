"""Read and normalise Solidity source so copies can be compared fairly."""
import re
from pathlib import Path

import numpy as np

TOKEN_RE = re.compile(r"[A-Za-z_$][A-Za-z0-9_$]*|0x[0-9a-fA-F]+|\d+|\"(?:\\.|[^\"\\])*\"|'(?:\\.|[^'\\])*'|\S")
_COMMENT_OR_STRING = re.compile(
    r"//[^\n]*|/\*.*?\*/|\"(?:\\.|[^\"\\])*\"|'(?:\\.|[^'\\])*'", re.S)
_PRAGMA_LINE = re.compile(r"^\s*(pragma\s[^;]*;|//\s*SPDX-License-Identifier:[^\n]*)\s*$", re.M)


def read_source(path) -> str:
    """Read one .sol file, or every .sol file in a folder (multi-file contracts),
    in a fixed order so the result is the same on every run."""
    p = Path(path)
    if p.is_dir():
        files = sorted(p.rglob("*.sol"))
        return "\n".join(f.read_text(errors="ignore") for f in files)
    return p.read_text(errors="ignore")


def strip_comments(src: str) -> str:
    """Remove // and /* */ comments but keep string literals intact."""
    def repl(m):
        s = m.group(0)
        return s if s[0] in "\"'" else (" " if s.startswith("/*") else "")
    return _COMMENT_OR_STRING.sub(repl, src)


def normalise(src: str) -> str:
    """Comments, pragma/licence lines and all whitespace differences removed."""
    s = strip_comments(src)
    s = _PRAGMA_LINE.sub("", s)
    return " ".join(TOKEN_RE.findall(s))


def tokens(norm: str):
    return norm.split(" ") if norm else []


_NUM_RE = re.compile(r"^(0x[0-9a-fA-F]+|\d+)$")


def abstract_tokens(toks):
    """For near-duplicate search only: replace string and number literals with
    placeholders, so clones that differ only in token names, symbols or
    supply figures still match (so-called type-2 clones)."""
    out = []
    for t in toks:
        if t[:1] in "\"'":
            out.append("<S>")
        elif _NUM_RE.match(t):
            out.append("<N>")
        else:
            out.append(t)
    return out


# ---- MinHash -------------------------------------------------------------

def _token_hashes(toks):
    # Stable 64-bit hash per token (Python's hash() changes between runs).
    import zlib
    cache = {}
    out = np.empty(len(toks), dtype=np.uint64)
    for i, t in enumerate(toks):
        h = cache.get(t)
        if h is None:
            b = t.encode()
            h = (zlib.crc32(b) << 32) | zlib.adler32(b)
            cache[t] = h
        out[i] = h
    return out


def shingle_hashes(toks, k):
    """Hashes of all k-token windows, combined with wrap-around arithmetic."""
    if len(toks) < k:
        k = max(1, len(toks))
    if not toks:
        return np.zeros(1, dtype=np.uint64)
    th = _token_hashes(toks)
    n = len(th) - k + 1
    acc = np.zeros(n, dtype=np.uint64)
    mult = np.uint64(1099511628211)  # FNV prime
    with np.errstate(over="ignore"):
        for j in range(k):
            acc = acc * mult + th[j:j + n]
    return np.unique(acc)


def make_perms(num_perm, seed):
    rng = np.random.default_rng(seed)
    a = rng.integers(1, (1 << 61) - 1, size=num_perm, dtype=np.uint64) | np.uint64(1)
    b = rng.integers(0, (1 << 61) - 1, size=num_perm, dtype=np.uint64)
    return a, b


def minhash(sh, perms, chunk=20000):
    a, b = perms
    sig = np.full(len(a), np.iinfo(np.uint64).max, dtype=np.uint64)
    with np.errstate(over="ignore"):
        for i in range(0, len(sh), chunk):
            part = sh[i:i + chunk]
            # (a*x + b) with 64-bit wrap-around; odd a makes this a permutation.
            vals = a[:, None] * part[None, :] + b[:, None]
            sig = np.minimum(sig, vals.min(axis=1))
    return sig


def jaccard_estimate(sig1, sig2):
    return float(np.mean(sig1 == sig2))
