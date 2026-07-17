"""
Ablation Study Runner — Tests individual component contributions on MA→RO.
We already have: Full Model and Source-Only from Phase 2.
This adds: No FDA, No ProSFDA, No Self-Training configs.
"""
import subprocess
import csv
import os
import time

SEED = 42
EPOCHS = 50
BATCH_SIZE = 256

# Ablation configurations (name, flags)
ABLATION_CONFIGS = [
    # Already have full model and source-only from Phase 2 — skip those
    ("ablation_no_fda",           ["--no_prosfda"]),                          # No FDA, but with self-training
    ("ablation_no_prosfda",       ["--use_fda", "--no_prosfda"]),             # FDA on, ProSFDA off
    ("ablation_no_self_training", ["--use_fda", "--no_self_training"]),       # FDA on, self-training off
    ("ablation_fda_only",         ["--use_fda", "--no_prosfda", "--no_self_training"]),  # Only FDA, no adaptation
]

def run_ablation(name, extra_flags):
    cmd = [
        "python", "train.py",
        "--source_domain", "MA",
        "--target_domain", "RO",
        "--seed", str(SEED),
        "--epochs", str(EPOCHS),
        "--batch_size", str(BATCH_SIZE),
        "--experiment_name", name,
    ] + extra_flags

    print(f"\n{'='*70}")
    print(f"  ABLATION: {name}")
    print(f"  Flags: {' '.join(extra_flags)}")
    print(f"{'='*70}")

    start = time.time()
    result = subprocess.run(cmd, capture_output=False)
    elapsed = (time.time() - start) / 60.0
    status = "OK" if result.returncode == 0 else f"FAIL (exit {result.returncode})"
    print(f"  FINISHED: {status} in {elapsed:.1f} min")
    return result.returncode

def main():
    print("=" * 70)
    print("  ABLATION STUDY — MA→RO, Seed 42")
    print("=" * 70)

    for name, flags in ABLATION_CONFIGS:
        run_ablation(name, flags)

    # Compile all results (Phase 2 + Ablation)
    print("\n\n=== ABLATION SUMMARY ===")
    rows = []
    for root, dirs, files in os.walk("results"):
        if "final_summary.csv" in files:
            path = os.path.join(root, "final_summary.csv")
            with open(path) as f:
                reader = csv.DictReader(f)
                for row in reader:
                    if row["source"] == "MA" and row["target"] == "RO":
                        rows.append(row)

    rows.sort(key=lambda x: float(x["best_f1"]), reverse=True)
    print(f"{'Config':<45} {'Best F1':>10}")
    print("-" * 57)
    for r in rows:
        print(f"{r['experiment']:<45} {float(r['best_f1'])*100:>9.2f}%")

    # Save ablation summary
    with open("results/ablation_summary.csv", 'w', newline='') as f:
        w = csv.writer(f)
        w.writerow(["config", "best_f1"])
        for r in rows:
            w.writerow([r["experiment"], r["best_f1"]])
    print(f"\nSaved to results/ablation_summary.csv")

if __name__ == "__main__":
    main()
