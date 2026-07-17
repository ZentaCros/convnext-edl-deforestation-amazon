"""
Generate all figures for the FYP report.
Run AFTER Phase 2 experiments and Phase 3 ablation are complete.
Produces: training curves, comparison bar chart, ablation chart, and uncertainty analysis.
"""
import os
import csv
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.colors import ListedColormap

plt.rcParams.update({
    'figure.facecolor': '#0d1117',
    'axes.facecolor': '#161b22',
    'axes.edgecolor': '#30363d',
    'axes.labelcolor': '#c9d1d9',
    'text.color': '#c9d1d9',
    'xtick.color': '#8b949e',
    'ytick.color': '#8b949e',
    'grid.color': '#21262d',
    'font.family': 'sans-serif',
    'font.size': 11,
})

RESULTS_DIR = "results"
FIGURES_DIR = "figures"
os.makedirs(FIGURES_DIR, exist_ok=True)

# ===================== HELPER =====================
def load_metrics_csv(path):
    """Load a metrics.csv file and return dict of lists."""
    data = {"Epoch": [], "Train Loss": [], "Val F1_Score": [], "Val Precision": [], "Val Recall": []}
    with open(path) as f:
        reader = csv.DictReader(f)
        for row in reader:
            data["Epoch"].append(int(row["Epoch"]))
            data["Train Loss"].append(float(row["Train Loss"]))
            data["Val F1_Score"].append(float(row["Val F1_Score"]))
            data["Val Precision"].append(float(row["Val Precision"]))
            data["Val Recall"].append(float(row["Val Recall"]))
    return data

# ===================== FIGURE 1: Training Curves =====================
def fig1_training_curves():
    """F1 Score over epochs for all 3 seeds of MA→RO."""
    fig, ax = plt.subplots(figsize=(10, 6))
    colors = ['#58a6ff', '#f78166', '#7ee787']
    
    for i, seed in enumerate([42, 123, 456]):
        csv_path = os.path.join(RESULTS_DIR, f"full_MA_to_RO_seed{seed}", "metrics.csv")
        if not os.path.exists(csv_path):
            continue
        data = load_metrics_csv(csv_path)
        ax.plot(data["Epoch"], [f*100 for f in data["Val F1_Score"]], 
                color=colors[i], linewidth=2, label=f"Seed {seed}", alpha=0.9)
    
    ax.set_xlabel("Epoch", fontsize=12)
    ax.set_ylabel("Target F1 Score (%)", fontsize=12)
    ax.set_title("MA → RO: Training Convergence (3 Seeds)", fontsize=14, fontweight='bold', color='#58d4f0')
    ax.legend(facecolor='#161b22', edgecolor='#30363d')
    ax.grid(True, alpha=0.3)
    ax.set_ylim(0, 70)
    plt.tight_layout()
    plt.savefig(os.path.join(FIGURES_DIR, "fig1_training_curves.png"), dpi=200, facecolor='#0d1117')
    plt.close()
    print("✅ Figure 1: Training curves saved")

# ===================== FIGURE 2: Domain Pair Comparison Bar Chart =====================
def fig2_domain_comparison():
    """Bar chart comparing F1 across domain pairs (ours vs base paper)."""
    pairs = ["MA → RO", "RO → MA", "PA → RO"]
    base_paper = [42, 73, 42]  # FC-DANN reported metrics
    
    # Collect our results
    our_means = []
    our_stds = []
    pair_keys = [("MA", "RO"), ("RO", "MA"), ("PA", "RO")]
    
    for src, tgt in pair_keys:
        f1_scores = []
        for seed in [42, 123, 456]:
            summary_path = os.path.join(RESULTS_DIR, f"full_{src}_to_{tgt}_seed{seed}", "final_summary.csv")
            if os.path.exists(summary_path):
                with open(summary_path) as f:
                    reader = csv.DictReader(f)
                    for row in reader:
                        f1_scores.append(float(row["best_f1"]) * 100)
        if f1_scores:
            our_means.append(np.mean(f1_scores))
            our_stds.append(np.std(f1_scores))
        else:
            our_means.append(0)
            our_stds.append(0)
    
    x = np.arange(len(pairs))
    width = 0.35
    
    fig, ax = plt.subplots(figsize=(10, 6))
    bars1 = ax.bar(x - width/2, base_paper, width, label='Base Paper (FC-DANN)', 
                   color='#8b949e', edgecolor='#30363d', linewidth=1.5)
    bars2 = ax.bar(x + width/2, our_means, width, yerr=our_stds, capsize=5,
                   label='Ours (ConvNeXt + EDL)', color='#58a6ff', edgecolor='#1f6feb', linewidth=1.5)
    
    # Add value labels
    for bar, val in zip(bars1, base_paper):
        ax.text(bar.get_x() + bar.get_width()/2, bar.get_height() + 1, f'{val:.0f}%',
                ha='center', va='bottom', fontsize=10, color='#8b949e')
    for bar, val, std in zip(bars2, our_means, our_stds):
        ax.text(bar.get_x() + bar.get_width()/2, bar.get_height() + std + 1, f'{val:.1f}%',
                ha='center', va='bottom', fontsize=10, color='#58a6ff')
    
    ax.set_xlabel("Domain Adaptation Pair", fontsize=12)
    ax.set_ylabel("F1 Score (%)", fontsize=12)
    ax.set_title("Cross-Domain Performance Comparison", fontsize=14, fontweight='bold', color='#58d4f0')
    ax.set_xticks(x)
    ax.set_xticklabels(pairs)
    ax.legend(facecolor='#161b22', edgecolor='#30363d')
    ax.set_ylim(0, 85)
    ax.grid(True, alpha=0.3, axis='y')
    plt.tight_layout()
    plt.savefig(os.path.join(FIGURES_DIR, "fig2_domain_comparison.png"), dpi=200, facecolor='#0d1117')
    plt.close()
    print("✅ Figure 2: Domain comparison bar chart saved")

# ===================== FIGURE 3: Ablation Study =====================
def fig3_ablation():
    """Horizontal bar chart showing ablation results."""
    # Collect all MA→RO ablation results
    configs = []
    f1_scores = []
    
    ablation_map = {
        "full_MA_to_RO_seed42": "Full Model (All Components)",
        "source_only_MA_to_RO_seed42": "Source-Only (No Adaptation)",
        "ablation_no_fda_MA_to_RO_seed42": "No FDA",
        "ablation_no_prosfda_MA_to_RO_seed42": "No ProSFDA",
        "ablation_no_self_training_MA_to_RO_seed42": "No Self-Training",
        "ablation_fda_only_MA_to_RO_seed42": "FDA Only",
    }
    
    for folder_name, display_name in ablation_map.items():
        summary_path = os.path.join(RESULTS_DIR, folder_name, "final_summary.csv")
        if os.path.exists(summary_path):
            with open(summary_path) as f:
                reader = csv.DictReader(f)
                for row in reader:
                    configs.append(display_name)
                    f1_scores.append(float(row["best_f1"]) * 100)
    
    if not configs:
        print("⚠️  Figure 3: No ablation results found yet. Skipping.")
        return
    
    # Sort by F1
    sorted_pairs = sorted(zip(f1_scores, configs))
    f1_scores, configs = zip(*sorted_pairs)
    
    fig, ax = plt.subplots(figsize=(10, 5))
    colors = ['#58a6ff' if 'Full' in c else '#f78166' if 'Source' in c else '#7ee787' for c in configs]
    bars = ax.barh(configs, f1_scores, color=colors, edgecolor='#30363d', linewidth=1.5)
    
    for bar, val in zip(bars, f1_scores):
        ax.text(bar.get_width() + 0.5, bar.get_y() + bar.get_height()/2, f'{val:.1f}%',
                va='center', fontsize=10)
    
    ax.set_xlabel("F1 Score (%)", fontsize=12)
    ax.set_title("Ablation Study: Component Contributions (MA → RO)", fontsize=14, fontweight='bold', color='#58d4f0')
    ax.set_xlim(0, max(f1_scores) + 8)
    ax.grid(True, alpha=0.3, axis='x')
    plt.tight_layout()
    plt.savefig(os.path.join(FIGURES_DIR, "fig3_ablation.png"), dpi=200, facecolor='#0d1117')
    plt.close()
    print("✅ Figure 3: Ablation chart saved")

# ===================== FIGURE 4: All Domain Training Curves =====================
def fig4_all_domains():
    """Training curves for all 3 domain pairs (seed 42 only)."""
    fig, axes = plt.subplots(1, 3, figsize=(18, 5))
    
    domain_pairs = [("MA", "RO"), ("RO", "MA"), ("PA", "RO")]
    titles = ["MA → RO", "RO → MA", "PA → RO"]
    
    for idx, (src, tgt) in enumerate(domain_pairs):
        ax = axes[idx]
        csv_path = os.path.join(RESULTS_DIR, f"full_{src}_to_{tgt}_seed42", "metrics.csv")
        if os.path.exists(csv_path):
            data = load_metrics_csv(csv_path)
            ax.plot(data["Epoch"], [f*100 for f in data["Val F1_Score"]], color='#58a6ff', linewidth=2, label='F1')
            ax.plot(data["Epoch"], [p*100 for p in data["Val Precision"]], color='#7ee787', linewidth=1.5, alpha=0.7, label='Precision')
            ax.plot(data["Epoch"], [r*100 for r in data["Val Recall"]], color='#f78166', linewidth=1.5, alpha=0.7, label='Recall')
        
        ax.set_title(titles[idx], fontsize=13, fontweight='bold', color='#58d4f0')
        ax.set_xlabel("Epoch")
        ax.set_ylabel("Score (%)")
        ax.legend(facecolor='#161b22', edgecolor='#30363d', fontsize=9)
        ax.grid(True, alpha=0.3)
        ax.set_ylim(0, 70)
    
    plt.tight_layout()
    plt.savefig(os.path.join(FIGURES_DIR, "fig4_all_domains.png"), dpi=200, facecolor='#0d1117')
    plt.close()
    print("✅ Figure 4: All domain training curves saved")

# ===================== FIGURE 5: Loss Curves =====================
def fig5_loss_curves():
    """Training loss over epochs for all domain pairs."""
    fig, ax = plt.subplots(figsize=(10, 6))
    colors = {'MA_RO': '#58a6ff', 'RO_MA': '#f78166', 'PA_RO': '#7ee787'}
    
    for (src, tgt), color in zip([("MA", "RO"), ("RO", "MA"), ("PA", "RO")], colors.values()):
        csv_path = os.path.join(RESULTS_DIR, f"full_{src}_to_{tgt}_seed42", "metrics.csv")
        if os.path.exists(csv_path):
            data = load_metrics_csv(csv_path)
            ax.plot(data["Epoch"], data["Train Loss"], color=color, linewidth=2, label=f'{src}→{tgt}')
    
    ax.set_xlabel("Epoch", fontsize=12)
    ax.set_ylabel("Training Loss", fontsize=12)
    ax.set_title("Training Loss Convergence", fontsize=14, fontweight='bold', color='#58d4f0')
    ax.legend(facecolor='#161b22', edgecolor='#30363d')
    ax.grid(True, alpha=0.3)
    plt.tight_layout()
    plt.savefig(os.path.join(FIGURES_DIR, "fig5_loss_curves.png"), dpi=200, facecolor='#0d1117')
    plt.close()
    print("✅ Figure 5: Loss curves saved")

# ===================== MAIN =====================
if __name__ == "__main__":
    print("=" * 50)
    print("  GENERATING REPORT FIGURES")
    print("=" * 50)
    
    fig1_training_curves()
    fig2_domain_comparison()
    fig3_ablation()
    fig4_all_domains()
    fig5_loss_curves()
    
    print(f"\n📊 All figures saved to {FIGURES_DIR}/")
