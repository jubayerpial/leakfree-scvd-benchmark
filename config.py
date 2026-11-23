"""Settings shared by all scripts. Edit the values in CAPITALS if needed."""
import os
from pathlib import Path

# Your free Etherscan API key (one key works for Ethereum and BSC via Etherscan API V2).
# Set it as an environment variable rather than typing it into this file:
#   Colab:  import os; os.environ["ETHERSCAN_API_KEY"] = "YOUR_KEY"
#   Laptop: export ETHERSCAN_API_KEY=YOUR_KEY
ETHERSCAN_API_KEY = os.environ.get("ETHERSCAN_API_KEY", "")

ETHERSCAN_URL = "https://api.etherscan.io/v2/api"

# Free NodeReal (MegaNode) key, used only for BSC deployment dates, because
# Etherscan's free plan does not cover BSC creation data. Get one at
# https://nodereal.io/meganode and set NODEREAL_API_KEY the same way.
NODEREAL_API_KEY = os.environ.get("NODEREAL_API_KEY", "")
NODEREAL_REQUESTS_PER_SECOND = 5
CHAIN_IDS = {"ethereum": 1, "bsc": 56}

# Free tier allows about 3 requests per second. Stay a little under it.
REQUESTS_PER_SECOND = 2.5

# How many contracts to sample per chain. Start small (e.g. 500) to test,
# then raise to the full size (e.g. 30000).
SAMPLE_SIZE = {"ethereum": 30000, "bsc": 30000}
RANDOM_SEED = 42

# Near-duplicate threshold: two contracts whose token 5-grams overlap by at
# least this Jaccard similarity are treated as the same contract.
NEAR_DUP_THRESHOLD = 0.90
SHINGLE_SIZE = 5
MINHASH_PERMUTATIONS = 128

# Time split for Ethereum (dates are deployment dates, UTC).
# Contracts deployed before TEST_START are for training (the newest 15% of
# them for validation); contracts deployed on or after TEST_START are the
# test set, reported per year. BSC is a separate cross-chain test set.
TEST_START = "2022-01-01"

ROOT = Path(__file__).resolve().parent
DATA = ROOT / "data"
DATA.mkdir(exist_ok=True)
