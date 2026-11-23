"""
Step 18 - DeFi-behaviour features (Part B, our method)

Tool-label detectors look for bug PATTERNS (reentrancy, timestamps...). Real hacks are
mostly logic, accounting and price bugs (step 14). So we describe each contract by what
it DOES with value, function by function:

  primitives (inside one function)
    price_read     reads a manipulable price: getReserves, getAmountsOut, slot0,
                   latestAnswer/latestRoundData, getPrice, pricePerShare, exchangeRate...
    self_balance   uses balanceOf(address(this)) or address(this).balance
    pays_out       sends value: transfer / safeTransfer / transferFrom / call{value:}
    low_call       low-level call / delegatecall
    mint_burn      _mint / _burn / mint( / burn(
    share_math     reward / share / dividend / perShare / rewardDebt / exchange-rate maths
    division       number of '/' operations (rounding risk)
    swap_lp        swap / addLiquidity / removeLiquidity / sync / skim
    signature      ecrecover / ECDSA / permit / SignatureChecker
    nonce          nonce / deadline / usedSignatures (replay protection)
    sets_priv      writes owner / admin / operator / fee / rate / router variables
    loop           for / while
    fee_logic      fee / tax inside a transfer function

  context of the function
    open           external/public, changes state (not view/pure), and NOT guarded
                   (no only*/auth/hasRole modifier, no msg.sender check, no guard modifier
                   defined in this contract that checks msg.sender)
    callback       uniswapV2Call, pancakeCall, onFlashLoan, executeOperation,
                   receiveFlashLoan, onERC721Received, tokensReceived, receive, fallback
    reentrancy_guard  nonReentrant / lock modifier

  risky combinations (counted over the OPEN functions only)
    R_price_payout    reads a price or own balance AND pays out
    R_open_call       makes a low-level call
    R_open_mint       mints/burns or sets a privileged variable
    R_share_payout    does reward/share maths AND pays out
    R_sig_no_nonce    checks a signature without nonce/deadline
    R_callback_pay    callback that pays out
    R_balance_accounting  uses own balance in share/mint maths (donation/inflation attacks)
    R_fee_pair        transfer-with-fee that touches a pair/sync/skim

Nothing here was tuned on the test hacks: the feature list is fixed before step 19,
and this step prints comparisons for hacks up to 2024 only (the training period).

Output: data/defi_features.csv.gz  (one row per contract in the corpus)
"""
import csv
import gzip
import re
from collections import defaultdict

import numpy as np

import config
from step14_exploit_analysis import load_corpus

# --- patterns on normalised code (tokens separated by single spaces) ------------------
P = lambda s: re.compile(s, re.I)
PRICE = P(r"\b(getReserves|getAmountsOut|getAmountOut|getAmountsIn|slot0|latestAnswer|latestRoundData|"
          r"getPrice\w*|get_price\w*|price\w*|pricePerShare|getPricePerFullShare|exchangeRate\w*|"
          r"getRate|get_virtual_price|consult|quote\w*|getUnderlyingPrice|totalAssets|convertTo\w+)\b")
SELF_BAL = P(r"balanceOf \( address \( this \) \)|address \( this \) \. balance")
PAYS = P(r"\. (transfer|safeTransfer|transferFrom|safeTransferFrom|sendValue) \(|\. call \{ value|"
         r"\. send \(|_transfer \(")
LOWCALL = P(r"\. (call|delegatecall|staticcall) [\({]")
MINTBURN = P(r"\b_?(mint|burn)\w* \(")
SHARE = P(r"\b(\w*reward\w*|\w*share\w*|\w*dividend\w*|\w*perShare\w*|rewardDebt|accumulated\w*|"
          r"pending\w*|\w*interest\w*|\w*index\w*|exchangeRate\w*)\b")
SWAP = P(r"\b(\w*swap\w*|addLiquidity\w*|removeLiquidity\w*|sync|skim)\b")
SIG = P(r"\b(ecrecover|ECDSA|recover|permit|SignatureChecker|isValidSignature\w*|_hashTypedData\w*)\b")
NONCE = P(r"\b(\w*nonce\w*|deadline|expir\w*|used\w*Sig\w*|\w*usedHash\w*)\b")
PRIV = P(r"\b(owner|_owner|admin|operator|governance|\w*fee\w*|\w*rate|router|\w*oracle\w*|"
         r"treasury|minter|implementation)\b = [^=]")
LOOP = P(r"\b(for|while) \(")
FEE = P(r"\b(\w*fee\w*|\w*tax\w*)\b")
PAIR = P(r"\b(\w*pair\w*|sync|skim|uniswapV2Pair)\b")
MSG_CHECK = P(r"msg \. sender [=!] =|= = msg \. sender|! = msg \. sender|hasRole \(|_checkOwner \(|"
              r"_checkRole \(|_onlyOwner \(|isOwner \(|\bauth\b|require \( \w*[Aa]dmin")
GUARD_MOD = P(r"\b(only\w*|auth|requiresAuth|isAuthorized|whenNotPaused)\b")
REENT_MOD = P(r"\b(nonReentrant|lock|noReentrancy|reentrancyGuard)\b")
CALLBACK = P(r"^(uniswapV2Call|pancakeCall|\w+Call|onFlashLoan|executeOperation|receiveFlashLoan|"
             r"onERC721Received|onERC1155Received|tokensReceived|uniswapV3SwapCallback|"
             r"\w*Callback|receive|fallback)$")
DIV = re.compile(r"(?<![/*]) / (?![/*=])")
HEADER_END = re.compile(r"[{;]")

PRIMS = ["price_read", "self_balance", "pays_out", "low_call", "mint_burn", "share_math", "division",
         "swap_lp", "signature", "nonce", "sets_priv", "loop", "fee_logic"]
RISKS = ["R_price_payout", "R_open_call", "R_open_mint", "R_share_payout", "R_sig_no_nonce",
         "R_callback_pay", "R_balance_accounting", "R_fee_pair"]


def split_functions(code):
    """Yield (kind, name, header, body) for every function/modifier with a body."""
    toks = code.split(" ")
    i, n = 0, len(toks)
    while i < n:
        t = toks[i]
        if t in ("function", "modifier", "constructor", "receive", "fallback") and \
                (t != "receive" and t != "fallback" or (i + 1 < n and toks[i + 1] == "(")):
            kind = "modifier" if t == "modifier" else "function"
            name = toks[i + 1] if t in ("function", "modifier") and i + 1 < n else t
            j = i + 1
            while j < n and toks[j] not in ("{", ";"):
                j += 1
            header = " ".join(toks[i:j])
            if j >= n or toks[j] == ";":                  # declaration without body
                i = j + 1
                continue
            depth, k = 0, j
            while k < n:
                if toks[k] == "{":
                    depth += 1
                elif toks[k] == "}":
                    depth -= 1
                    if depth == 0:
                        break
                k += 1
            yield kind, name, header, " ".join(toks[j + 1:k])
            i = k + 1
        else:
            i += 1


def features(code):
    funcs = list(split_functions(code))
    guard_mods = {name for kind, name, _, body in funcs if kind == "modifier" and MSG_CHECK.search(body)}
    f = defaultdict(float)
    n_fn = n_ext = n_open = 0
    for kind, name, header, body in funcs:
        if kind != "function":
            continue
        n_fn += 1
        txt = header + " " + body
        prim = {
            "price_read": bool(PRICE.search(body)),
            "self_balance": bool(SELF_BAL.search(body)),
            "pays_out": bool(PAYS.search(body)),
            "low_call": bool(LOWCALL.search(body)),
            "mint_burn": bool(MINTBURN.search(body)),
            "share_math": bool(SHARE.search(body)) and bool(DIV.search(body) or " * " in body),
            "division": len(DIV.findall(body)),
            "swap_lp": bool(SWAP.search(body)),
            "signature": bool(SIG.search(body)),
            "nonce": bool(NONCE.search(txt)),
            "sets_priv": bool(PRIV.search(body)),
            "loop": bool(LOOP.search(body)),
            "fee_logic": bool(FEE.search(txt)) and "transfer" in name.lower(),
        }
        for p in PRIMS:
            f["n_" + p] += prim[p]
        visible = bool(re.search(r"\b(external|public)\b", header)) or name in ("receive", "fallback")
        changes = not re.search(r"\b(view|pure)\b", header) and name != "constructor"
        mods_used = set(re.findall(r"\b(\w+)\b", header))
        guarded = bool(GUARD_MOD.search(header)) or bool(mods_used & guard_mods) or bool(MSG_CHECK.search(body))
        is_cb = bool(CALLBACK.match(name))
        f["n_reentrancy_guard"] += bool(REENT_MOD.search(header))
        f["n_callback"] += is_cb and visible
        if visible and changes:
            n_ext += 1
        if not (visible and changes and not guarded):
            continue
        n_open += 1
        f["R_price_payout"] += (prim["price_read"] or prim["self_balance"]) and prim["pays_out"]
        f["R_open_call"] += prim["low_call"]
        f["R_open_mint"] += prim["mint_burn"] or prim["sets_priv"]
        f["R_share_payout"] += prim["share_math"] and prim["pays_out"]
        f["R_sig_no_nonce"] += prim["signature"] and not prim["nonce"]
        f["R_callback_pay"] += is_cb and prim["pays_out"]
        f["R_balance_accounting"] += prim["self_balance"] and (prim["share_math"] or prim["mint_burn"])
        f["R_fee_pair"] += prim["fee_logic"] and bool(PAIR.search(body))
        f["open_price_read"] += prim["price_read"]
        f["open_pays_out"] += prim["pays_out"]
        f["open_swap_lp"] += prim["swap_lp"]
    f["n_functions"] = n_fn
    f["n_external"] = n_ext
    f["n_open"] = n_open
    f["open_share"] = n_open / n_ext if n_ext else 0.0
    f["n_guard_modifiers"] = len(guard_mods)
    f["risk_total"] = sum(f[r] for r in RISKS)
    # era nuisance: syntax that only exists in Solidity >= 0.8 (used only as a check in step 19)
    f["era_08"] = float(bool(re.search(r"\bunchecked \{|\berror \w+ \(|\brevert \w+ \(|type \( uint\d* \) \. max",
                                       code)))
    return f


COLUMNS = (["n_" + p for p in PRIMS] + ["n_reentrancy_guard", "n_callback"] + RISKS +
           ["open_price_read", "open_pays_out", "open_swap_lp", "n_functions", "n_external", "n_open",
            "open_share", "n_guard_modifiers", "risk_total", "era_08"])


def main():
    rows = load_corpus()
    out = config.DATA / "defi_features.csv.gz"
    print(f"Extracting DeFi-behaviour features for {len(rows):,} contracts...")
    feats = []
    with gzip.open(out, "wt", newline="") as fh:
        w = csv.writer(fh)
        w.writerow(["split", "chain", "address"] + COLUMNS)
        for i, r in enumerate(rows):
            f = features(r["code"])
            feats.append(f)
            w.writerow([r["split"], r["chain"], r["address"]] + [round(f[c], 4) for c in COLUMNS])
            if (i + 1) % 3000 == 0:
                print(f"  {i + 1:,} / {len(rows):,}")
    print(f"Saved {out.relative_to(config.ROOT)}")

    # descriptive check on the TRAINING period only (hacks up to 2024)
    types = config.DATA / "exploit_types.csv"
    if not types.exists():
        return
    info = {(r["chain"], r["address"]): r for r in csv.DictReader(types.open())}
    hack, ordi = [], []
    for r, f in zip(rows, feats):
        if r["split"] == "exploit":
            t = info.get((r["chain"], r["address"]))
            if t and t["type"] != "EXCLUDE" and t.get("seen_in_training") != "1" and t["date"][:4] <= "2024":
                hack.append(f)
        elif r["split"] in ("eth_test_time", "bsc_test"):
            ordi.append(f)
    print(f"\nTraining-period hacks (<= 2024): {len(hack)}; ordinary contracts: {len(ordi):,}")
    print(f"  {'feature':24s} {'hacked: share > 0':>18s} {'ordinary: share > 0':>20s}")
    for c in RISKS + ["n_price_read", "n_self_balance", "n_share_math", "n_signature", "n_callback", "era_08"]:
        a = np.mean([h[c] > 0 for h in hack]) if hack else float("nan")
        b = np.mean([o[c] > 0 for o in ordi])
        print(f"  {c:24s} {a:18.0%} {b:20.0%}")
    print(f"  {'median open functions':24s} {np.median([h['n_open'] for h in hack]):18.0f} "
          f"{np.median([o['n_open'] for o in ordi]):20.0f}")


if __name__ == "__main__":
    main()
