# Leak-free smart contract benchmark, era-matched contracts and an exploit-trained detector

Data and code for the paper:

> Al Jubayer Pial. *Learning to Flag Exploitable DeFi Smart Contracts from Real Incidents: Tool Labels, Code Duplication and Deployment Era Mislead Detector Evaluation.* Under review, 2026.

The repository has everything needed to rebuild the benchmark and reproduce
every table and figure in the paper: contract addresses, deployment dates,
duplicate clusters, splits, Slither and Semgrep findings, labels, the
real-exploit list with attack types and all manual corrections, the 2,287
ordinary contracts deployed in 2024–2026 with their sampling records,
DeFi-behaviour features, model scores, result tables and figures, and the
scripts (steps 0–28).

**What is not included: contract source code.** The Smart Contract Sanctuary,
where the code comes from, has no licence that allows redistribution. Every
contract is public on Etherscan/BscScan, and `get_sources.py` downloads exactly
the same files again and checks them against published SHA-256 fingerprints.

## Quick check: the main result in about a minute

The detector of the paper (DeFi-LR, Section 6) can be checked from the
released files alone, with no source code or API key needed:

```bash
pip install -r requirements.txt
python quick_check.py
```

The script repeats the DeFi-LR part of step 19 with the same seed and data
order: it trains on exploits up to 2024 and tests on the 2025–26 exploits.
It should print a size-matched AUC of 0.726 (95% CI 0.673–0.777), with 50%
of hacked contracts in the top 20%, and then confirm that these match
`data/results/defi_model.csv`. This is the standard setting of the paper; the
era-matched results (Section 7) are in `data/results/era_matched.csv` and need
the full reproduction below.

## Full reproduction

```bash
pip install -r requirements.txt
export ETHERSCAN_API_KEY=...        # free key from etherscan.io (step 4 of get_sources)
python get_sources.py               # re-download the source code (~1-2 h, resumable)
python step10_build_corpus.py       # code + labels in one file
pip install semgrep                 # for step 26
git clone --depth 1 https://github.com/Decurity/semgrep-smart-contracts
python run_all.py                   # steps 11-28 and the paper figures, about 3-4 h on a CPU
```

Step 12 (CodeBERT) needs a GPU (a free Colab T4 is enough). Step 13
(duplicate effect) reads the Sanctuary files directly; run it after
`get_sources.py`. `run_all.py` writes logs to `data/logs/`, and
`python run_all.py --from N` continues after an interruption. All random
choices use seed 42. Step 24 (sampling the 2024–2026 contracts) is data
collection and is not re-run: its records are in `data/recent/`, and
`get_sources.py` re-downloads the verified source of every sampled contract.
Step 26 scans the complete Etherscan copy of every contract and downloads the
copies it does not have yet (needs `ETHERSCAN_API_KEY`). The Semgrep rules were
used at commit 2e878a89ac7b of Decurity/semgrep-smart-contracts.

To rebuild the benchmark itself from scratch (new sample, new dates, new
Slither run), run steps 0–9. The step-by-step guide is in each script's
header. Step 6 runs Slither 0.11.6 on about 18,000 contracts and takes many
hours. Step 9 needs the expert-labelled dataset of Salzano et al.:

```bash
git clone --depth 1 https://github.com/fsalzano/Empirical-Analysis-of-Vulnerability-Detection-Tools-for-Solidity-Smart-Contracts salzano
python step9_validate_labels.py --repo salzano
```

## Scripts

| Step | Script | What it does |
| --- | --- | --- |
| 0 | `step0_check_api.py` | Checks the Etherscan and NodeReal API keys |
| 1 | `step1_list_contracts.py` | Random sample of verified contracts from the Sanctuary |
| 2 | `step2_fetch_dates.py` | Deployment date of each contract |
| 3 | `step3_deduplicate.py` | Exact (SHA-256) and near (MinHash, Jaccard ≥ 0.90) duplicates, across both chains |
| 4 | `step4_time_split.py` | Time split (train ≤ 2021, test 2022/2023), BSC test set, random split |
| 5 | `step5_exploits.py` | Real exploits from DeFiHackLabs |
| 6–8 | `step6_slither.py`, `step7_labels.py`, `step8_exploit_slither.py` | Slither labels for benchmark and hacked contracts |
| 9 | `step9_validate_labels.py` | Slither labels against expert labels (Salzano et al.) |
| 10 | `step10_build_corpus.py` | One file with normalised code and labels |
| 11–13 | `step11_random_forest.py`, `step12_codebert.py`, `step13_duplicate_effect.py` | Detectors and the duplicate-leakage effect |
| 14–17 | `step14_exploit_analysis.py` … `step17_labels_sensitivity.py` | Detectors on real exploits, baselines, robustness, label rules |
| 18–21 | `step18_defi_features.py` … `step21_age_checks.py` | DeFi-behaviour features, DeFi-LR, method and age checks |
| 22 | `step22_paper_numbers.py` | Same-era paired test, `ALL_RESULTS.txt` |
| 23 | `step23_rolling_generic.py` | Rolling-origin evaluation (2023, 2024, 2025–26) and the design-free model |
| 24 | `step24_fetch_recent.py` | Samples contracts deployed 2024–2026 from random blocks (Ethereum, BSC; `--year` tops up one year) |
| 25 | `step25_recent_test.py` | Deduplicates the 2024–2026 contracts and tests the detector against them |
| 26 | `step26_second_tool.py` | Semgrep with the Decurity rules: agreement with Slither, detectors trained on Semgrep labels |
| 27 | `step27_era_diagnosis.py` | Why the standard comparison is optimistic (feature drift between eras) |
| 28 | `step28_era_matched.py` | Era-matched training (2024) and testing (2025–26), per chain, paired tests |
| | `figures_paper.py` | Figures 1–11 under their numbers in the paper |
| | `quick_check.py` | Main result from the released files only |
| | `run_all.py`, `fig7_pipeline.py`, `get_sources.py` | Run everything; pipeline diagram; re-download sources |
| | `config.py`, `textnorm.py`, `solcver.py`, `etherscan.py`, `nodereal.py`, `keccak.py` | Settings and shared helpers |

## Data (`data/`)

| File | Contents |
| --- | --- |
| `ethereum_sample.csv`, `bsc_sample.csv` | Sampled contracts: address, name, path inside the Sanctuary repository |
| `ethereum_dates.csv`, `bsc_dates.csv` | Deployment block, timestamp, date, creation transaction, creator |
| `dedup.csv` | SHA-256 of normalised code, size in tokens, duplicate cluster, `keep` (the one copy used) |
| `splits.csv`, `random_split.csv`, `split_summary.csv` | Time/chain split of the 18,517 deduplicated contracts (18,227 analysed by Slither) and the random-split reference |
| `slither_results.jsonl` | Slither findings per contract: detector, impact, confidence, functions, line ranges |
| `labels.csv`, `label_summary.csv` | 0/1 label per vulnerability class per contract |
| `label_validation.csv` | Precision/recall of each label rule against the Salzano et al. experts |
| `exploits_candidates.csv` | Exploit incidents taken from DeFiHackLabs, with vulnerable addresses |
| `exploit_slither.jsonl`, `exploit_summary.csv` | Slither on the hacked contracts |
| `exploit_types.csv` | Each hacked contract: incident, date, attack type, exclusion flags (227 kept, 223 incidents) |
| `defi_features.csv.gz` | The 32 DeFi-behaviour features per contract |
| `corpus_index.csv.gz` | The analysis corpus without code: split, year, labels, size in tokens, DeFi-word count |
| `defi_model_scores.csv` | DeFi-LR scores of the 2025–26 test exploits |
| `semgrep_findings.jsonl.gz` | Semgrep (Decurity rules) findings per contract |
| `recent/` | The 2024–2026 sample: `<chain>_index.csv` (every new contract found: block, date, creator, verified, name, compiler), `<chain>_blocks.txt` (sampled blocks), block ranges, and `kept.csv` (the 2,287 contracts kept after deduplication) |
| `results/` | Every result table; `ALL_RESULTS.txt` has all of them in one file |
| `figures/` | Figures 1–11 of the paper (PNG and PDF) |
| `SANCTUARY_COMMITS.txt` | Sanctuary commits the code was taken from (if recorded) |
| `MANIFEST.csv` | Size and SHA-256 of every data file |

Manual decisions about exploits (attack types and exclusions) are in the
`OVERRIDES` table at the top of `step14_exploit_analysis.py`, with a
one-line reason for each.

## Licences

- Code: MIT (`LICENSE`).
- Data made for this work: CC BY 4.0 (`DATA_LICENSE.md`).
- Exploit incident fields come from DeFiHackLabs (Apache-2.0). Addresses,
  dates and transactions are public blockchain data. See `DATA_LICENSE.md`.

## Citation

See `CITATION.cff`. Please also cite DeFiHackLabs, the Smart Contract
Sanctuary, Slither, Semgrep, the Decurity rules and Salzano et al. when you use
those parts.

## Notes

The code was written with the help of an AI assistant (Claude, Anthropic),
as declared in the paper. The author checked and ran all of it, and is
responsible for it.

Contact: Al Jubayer Pial, University of Technology Sydney
(AlJubayer.Pial@student.uts.edu.au). Please report problems as GitHub issues.
