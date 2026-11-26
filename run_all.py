"""
Re-run the analysis pipeline end to end (steps 11-28, then the final paper figures) and keep a log of each step.

  python run_all.py            # all steps, about 3-4 hours on Colab CPU
  python run_all.py --from 16  # continue from step 16 after a disconnect

Needs data/corpus.jsonl.gz, Slither results, data/emb/ (CodeBERT vectors) and
data/exploits_candidates.csv from steps 1-10 and 12. Step 13 (duplicate effect) reads
the Sanctuary source files and is run separately after the Sanctuary clone. Step 24 (collecting
recent contracts) is data collection and is not re-run; steps 25-28 use what it saved. Step 26 needs
semgrep and the Decurity rules folder (pip install semgrep; git clone ...semgrep-smart-contracts).
Logs: data/logs/stepNN.txt
"""
import argparse
import subprocess
import sys
import time

import config

STEPS = [(11, "step11_random_forest.py"), (12, "step12_codebert.py"), (14, "step14_exploit_analysis.py"),
         (15, "step15_trivial_baselines.py"), (16, "step16_robustness_bsc.py"),
         (17, "step17_labels_sensitivity.py"), (18, "step18_defi_features.py"), (19, "step19_defi_model.py"),
         (20, "step20_method_checks.py"), (21, "step21_age_checks.py"), (22, "step22_paper_numbers.py"),
         (23, "step23_rolling_generic.py"), (25, "step25_recent_test.py"), (26, "step26_second_tool.py"),
         (27, "step27_era_diagnosis.py"), (28, "step28_era_matched.py"),
         (29, "figures_paper.py")]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--from", dest="start", type=int, default=11)
    args = ap.parse_args()
    logs = config.DATA / "logs"
    logs.mkdir(exist_ok=True)
    for num, script in STEPS:
        if num < args.start:
            continue
        t0 = time.time()
        print(f"\n######## step {num}: {script}", flush=True)
        with (logs / f"step{num:02d}.txt").open("w") as log:
            proc = subprocess.Popen([sys.executable, script], stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True)
            for line in proc.stdout:
                print(line, end="", flush=True)
                log.write(line)
            proc.wait()
        if proc.returncode != 0:
            print(f"\nStep {num} failed (see data/logs/step{num:02d}.txt). Fix it, then: python run_all.py --from {num}")
            sys.exit(1)
        print(f"######## step {num} done in {(time.time() - t0) / 60:.1f} min", flush=True)
    print("\nAll steps done.")


if __name__ == "__main__":
    main()
