"""NodeReal MegaNode client, used for BSC deployment dates.

Etherscan's free plan does not return contract creation data for BSC, so we
use NodeReal's nr_getContractCreationTransaction (free tier) instead.
"""
import time

import requests

import config


class NodeRealError(RuntimeError):
    pass


class NodeReal:
    def __init__(self, api_key=None, rps=None, session=None):
        self.api_key = api_key or config.NODEREAL_API_KEY
        if not self.api_key:
            raise NodeRealError(
                "No NodeReal key. Set the NODEREAL_API_KEY environment variable (see README)."
            )
        self.url = f"https://bsc-mainnet.nodereal.io/v1/{self.api_key}"
        self.min_interval = 1.0 / (rps or config.NODEREAL_REQUESTS_PER_SECOND)
        self.session = session or requests.Session()
        self._last = 0.0

    def _call(self, method, params, retries=5):
        last_err = "unknown error"
        for attempt in range(retries):
            wait = self.min_interval - (time.time() - self._last)
            if wait > 0:
                time.sleep(wait)
            self._last = time.time()
            try:
                r = self.session.post(self.url, timeout=30, json={
                    "jsonrpc": "2.0", "id": 1, "method": method, "params": params})
                if r.status_code == 429:
                    raise requests.HTTPError("429 rate limited")
                r.raise_for_status()
                data = r.json()
            except (requests.RequestException, ValueError) as e:
                last_err = str(e)
                time.sleep(2 ** attempt)
                continue
            if data.get("error"):
                raise NodeRealError(str(data["error"]))
            res = data.get("result")
            # The response is sometimes wrapped in a second JSON-RPC envelope.
            while isinstance(res, dict) and "jsonrpc" in res:
                if res.get("error"):
                    raise NodeRealError(str(res["error"]))
                res = res.get("result")
            return res
        raise NodeRealError(f"Failed after {retries} attempts: {last_err}")

    def contract_creation(self, address):
        """Return dict in the same shape as Etherscan's getcontractcreation,
        or None if the address has no creation record."""
        res = self._call("nr_getContractCreationTransaction", [address])
        if not res:
            return None

        def as_int(v):
            return int(v, 16) if isinstance(v, str) and v.startswith("0x") else int(v)

        return {
            "contractAddress": (res.get("contractAddress") or address).lower(),
            "contractCreator": res.get("from", ""),
            "txHash": res.get("hash", ""),
            "blockNumber": as_int(res["blockNumber"]),
            "timestamp": as_int(res["timestamp"]),
        }
