# Data licence

The data files in `data/` that were created for this work (duplicate clusters,
splits, Slither and Semgrep findings, labels, attack-type assignments and exclusions,
the 2024–2026 sampling records and the list of contracts kept after deduplication,
DeFi-behaviour features, model scores, result tables and figures) are licensed
under the Creative Commons Attribution 4.0 International licence (CC BY 4.0):
https://creativecommons.org/licenses/by/4.0/

Please cite the paper (see `CITATION.cff`) when you use them.

## Third-party material

- **DeFiHackLabs** (https://github.com/SunWeb3Sec/DeFiHackLabs, Apache-2.0).
  The incident names, dates, losses, short descriptions, proof-of-concept file
  names and vulnerable addresses in `exploits_candidates.csv`, and the incident
  names and dates in the exploit files derived from it, come from DeFiHackLabs.
  They are redistributed under the Apache License 2.0
  (https://www.apache.org/licenses/LICENSE-2.0). We changed them as follows:
  selected and cut fields, added attack types, corrected addresses and excluded
  incidents (see `OVERRIDES` in `step14_exploit_analysis.py`).
- **Blockchain data.** Contract addresses, deployment blocks, timestamps,
  transaction hashes and creator addresses are public Ethereum and BNB Smart
  Chain records. Contract names and compiler versions in `recent/` are public
  verification metadata from Etherscan.
- **Semgrep rules.** `semgrep_findings.jsonl.gz` lists the names of the
  Decurity rules (https://github.com/Decurity/semgrep-smart-contracts) that
  fired on each contract; the rules themselves are not included.
- **Contract source code is not included.** It comes from the Smart Contract
  Sanctuary (https://github.com/tintinweb/smart-contract-sanctuary-ethereum and
  -bsc) and from Etherscan/BscScan. `get_sources.py` downloads it again.
- **Expert labels of Salzano et al.** are not redistributed. Only our summary
  of how Slither compares with them (`label_validation.csv`) is included. Get
  their dataset from the authors' repository.
