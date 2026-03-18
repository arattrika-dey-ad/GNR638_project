"""
Master runner — executes all 5 experimental scenarios in sequence.
Run: python run_all.py [--scenarios 1 2 3 4 5]
"""

import argparse
import subprocess
import sys
import os

SCENARIOS = {
    1: ("experiments/s1_linear_probe.py", "4.1 Linear Probe Transfer"),
    2: ("experiments/s2_finetune.py",     "4.2 Fine-Tuning Strategies"),
    3: ("experiments/s3_fewshot.py",      "4.3 Few-Shot Learning"),
    4: ("experiments/s4_corruption.py",   "4.4 Corruption Robustness"),
    5: ("experiments/s5_layerwise.py",    "4.5 Layer-Wise Probing"),
}


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--scenarios", nargs="+", type=int,
                        default=list(SCENARIOS.keys()),
                        help="Which scenarios to run (default: all)")
    args = parser.parse_args()

    base = os.path.dirname(os.path.abspath(__file__))

    for sid in args.scenarios:
        script, name = SCENARIOS[sid]
        print(f"\n{'#'*70}")
        print(f"#  Scenario {sid}: {name}")
        print(f"{'#'*70}\n")

        result = subprocess.run(
            [sys.executable, os.path.join(base, script)],
            cwd=base,
        )
        if result.returncode != 0:
            print(f"\n[ERROR] Scenario {sid} failed with code {result.returncode}")
            sys.exit(result.returncode)

    print("\n\nAll scenarios completed successfully.")


if __name__ == "__main__":
    main()
