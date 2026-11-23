"""Step 0: check that your API keys can read Ethereum and BSC data.

Run:  python step0_check_api.py
Takes a few seconds and uses 4 API calls.
Ethereum: source code and dates from Etherscan.
BSC: source code from Etherscan, dates from NodeReal.
"""
from datetime import datetime, timezone

from etherscan import Etherscan, EtherscanError
from nodereal import NodeReal, NodeRealError

# Two well-known verified contracts, one per chain.
TEST = {
    "ethereum": "0xdAC17F958D2ee523a2206206994597C13D831ec7",  # Tether USD (USDT)
    "bsc": "0xbb4CdB9CBd36B01bD1cBaEBF2De08d9173bc095c",       # Wrapped BNB (WBNB)
}


def creation(chain, addr, api):
    if chain == "bsc":
        return NodeReal().contract_creation(addr.lower())
    return api.contract_creation(chain, [addr])[0]


def main():
    api = Etherscan()
    ok = True
    for chain, addr in TEST.items():
        print(f"\n== {chain}: {addr}")
        try:
            src = api.source_code(chain, addr)
            n = len(src.get("SourceCode", "")) if src else 0
            print(f"  source code: OK ({src.get('ContractName')}, {n:,} characters)")
        except EtherscanError as e:
            ok = False
            print(f"  source code: FAILED -> {e}")
        source = "NodeReal" if chain == "bsc" else "Etherscan"
        try:
            info = creation(chain, addr, api)
            ts = int(info["timestamp"])
            date = datetime.fromtimestamp(ts, tz=timezone.utc).date()
            print(f"  creation date ({source}): OK ({date}, block {info['blockNumber']})")
        except (EtherscanError, NodeRealError, KeyError, IndexError, TypeError, ValueError) as e:
            ok = False
            print(f"  creation date ({source}): FAILED -> {e}")
    print("\nAll checks passed. Go to step 1." if ok else
          "\nSome checks failed. Send me the output above and I'll adjust the scripts.")


if __name__ == "__main__":
    main()
