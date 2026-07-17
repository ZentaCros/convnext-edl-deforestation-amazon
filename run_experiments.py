"""
Experiment Orchestrator for FYP Deforestation Detection.
Runs all domain pair × seed combinations sequentially.
Results are saved per-trial to CSV files for crash recovery.
"""
import subprocess
import csv
import os
import time

SEEDS = [42, 123, 456]
EPOCHS = 50
BATCH_SIZE = 256

# Priority 1 domain pairs
DOMAIN_PAIRS = [
    ("MA", "RO"),  # Primary: Cerrado → Amazon (Rondônia)
    ("RO", "MA"),  # Reverse: Amazon → Cerrado
    ("PA", "RO"),  # Within-biome: Amazon (Pará) → Amazon (Rondônia)
]

# Source-only baselines (no FDA, no self-training)
SOURCE_ONLY_PAIRS = [
    ("MA", "RO"),
    ("RO", "MA"),
    ("PA", "RO"),
]

def run_trial(source, target, seed, experiment_name, use_fda=True, epochs=EPOCHS):
    """Run a single training trial as a subprocess."""
    cmd = [
        "python", "train.py",
        "--source_domain", source,
        "--target_domain", target,
        "--seed", str(seed),
        "--epochs", str(epochs),
        "--batch_size", str(BATCH_SIZE),
        "--experiment_name", experiment_name,
    ]
    if use_fda:
        cmd.append("--use_fda")

    print(f"\n{'='*70}")
    print(f"  RUNNING: {experiment_name} | {source}→{target} | Seed={seed} | FDA={'ON' if use_fda else 'OFF'}")
    print(f"{'='*70}")

    start = time.time()
    result = subprocess.run(cmd, capture_output=False)
    elapsed = (time.time() - start) / 60.0

    status = "OK" if result.returncode == 0 else f"FAIL (exit {result.returncode})"
    print(f"  FINISHED: {status} in {elapsed:.1f} min")
    return result.returncode, elapsed

def collect_results():
    """Scan all results directories and compile a master summary CSV."""
    master_csv = "results/master_results.csv"
    rows = []

    for root, dirs, files in os.walk("results"):
        if "final_summary.csv" in files:
            path = os.path.join(root, "final_summary.csv")
            with open(path) as f:
                reader = csv.DictReader(f)
                for row in reader:
                    rows.append(row)

    if rows:
        with open(master_csv, 'w', newline='') as f:
            writer = csv.DictWriter(f, fieldnames=rows[0].keys())
            writer.writeheader()
            writer.writerows(rows)
        print(f"\n📊 Master results saved to {master_csv} ({len(rows)} trials)")

def main():
    print("=" * 70)
    print("  DEFORESTATION DETECTION - EXPERIMENT RUNNER")
    print("=" * 70)

    total_trials = len(DOMAIN_PAIRS) * len(SEEDS) + len(SOURCE_ONLY_PAIRS)
    print(f"  Total trials planned: {total_trials}")
    print(f"  Seeds: {SEEDS}")
    print(f"  Epochs: {EPOCHS}")
    print(f"  Batch size: {BATCH_SIZE}")

    completed = 0
    failed = 0

    # --- Full model trials (FDA + EDL + ProSFDA) ---
    for src, tgt in DOMAIN_PAIRS:
        for seed in SEEDS:
            rc, elapsed = run_trial(src, tgt, seed, "full", use_fda=True)
            if rc == 0:
                completed += 1
            else:
                failed += 1
            collect_results()  # Save progress after each trial

    # --- Source-only baselines (no FDA, no self-training) ---
    for src, tgt in SOURCE_ONLY_PAIRS:
        rc, elapsed = run_trial(src, tgt, 42, "source_only", use_fda=False)
        if rc == 0:
            completed += 1
        else:
            failed += 1
        collect_results()

    print(f"\n{'='*70}")
    print(f"  ALL DONE: {completed} completed, {failed} failed out of {total_trials}")
    print(f"{'='*70}")
    collect_results()

if __name__ == "__main__":
    main()
