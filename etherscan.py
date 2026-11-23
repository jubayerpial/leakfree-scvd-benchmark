"""Small Etherscan API V2 client with rate limiting and retries."""
import threading
import time

import requests

import config


class EtherscanError(RuntimeError):
    pass


class Etherscan:
    def __init__(self, api_key=None, rps=None, session=None):
        self.api_key = api_key or config.ETHERSCAN_API_KEY
        if not self.api_key:
            raise EtherscanError(
                "No API key. Set the ETHERSCAN_API_KEY environment variable (see README step 2)."
            )
        self.min_interval = 1.0 / (rps or config.REQUESTS_PER_SECOND)
        self.session = session or requests.Session()
        self._last = 0.0
        self._lock = threading.Lock()     # safe to share between worker threads

    def _wait_turn(self):
        with self._lock:
            wait = self.min_interval - (time.time() - self._last)
            if wait > 0:
                time.sleep(wait)
            self._last = time.time()

    def _get(self, chain, params, retries=5):
        params = dict(params, chainid=config.CHAIN_IDS[chain], apikey=self.api_key)
        last_err = "unknown error"
        for attempt in range(retries):
            self._wait_turn()
            try:
                r = self.session.get(config.ETHERSCAN_URL, params=params, timeout=30)
                r.raise_for_status()
                data = r.json()
            except (requests.RequestException, ValueError) as e:
                time.sleep(2 ** attempt)
                last_err = str(e)
                continue
            result = data.get("result")
            if data.get("status") == "1":
                return result
            # status 0: either "no data" or an error message in result
            msg = f"{data.get('message')}: {result}"
            if isinstance(result, str) and "rate limit" in result.lower():
                time.sleep(2 ** attempt)
                last_err = msg
                continue
            if data.get("message", "").lower().startswith("no data") or result == []:
                return []
            raise EtherscanError(msg)
        raise EtherscanError(f"Failed after {retries} attempts: {last_err}")

    def contract_creation(self, chain, addresses):
        """Up to 5 addresses per call. Returns list of dicts with
        contractAddress, contractCreator, txHash, blockNumber, timestamp."""
        if not 1 <= len(addresses) <= 5:
            raise ValueError("Etherscan accepts 1 to 5 addresses per call")
        return self._get(chain, {
            "module": "contract",
            "action": "getcontractcreation",
            "contractaddresses": ",".join(addresses),
        })

    def source_code(self, chain, address):
        res = self._get(chain, {
            "module": "contract",
            "action": "getsourcecode",
            "address": address,
        })
        return res[0] if res else None
