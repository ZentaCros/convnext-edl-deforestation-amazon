"""
Uncertainty Analysis — Phase 4
Loads the best model, runs inference on the target domain,
and analyzes EDL uncertainty vs prediction correctness.
"""
import os
import torch
import torch.nn.functional as F
import numpy as np
import csv
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from torch.utils.data import DataLoader
from models import DeforestationSOTA
from dataset import DeforestationDataset
from utils import log_change

plt.rcParams.update({
    'figure.facecolor': '#0d1117',
    'axes.facecolor': '#161b22',
    'axes.edgecolor': '#30363d',
    'axes.labelcolor': '#c9d1d9',
    'text.color': '#c9d1d9',
    'xtick.color': '#8b949e',
    'ytick.color': '#8b949e',
    'grid.color': '#21262d',
    'font.size': 11,
})

device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')

# Domain data mapping
DOMAIN_DATA = {
    "MA": [
        ("data/Cerrado_Images/18_08_2017_image_R220_63_MA.npy", "data/Cerrado_References/PAST_REFERENCE_FOR_2018_EPSG4674_R220_63_MA.npy"),
        ("data/Cerrado_Images/21_08_2018_image_R220_63_MA.npy", "data/Cerrado_References/REFERENCE_2018_EPSG4674_R220_63_MA.npy")
    ],
    "RO": [
        ("data/Amazon_Images/18_07_2016_image_R232_67_RO.npy", "data/Amazon_References/PAST_REFERENCE_FROM_1988_2017_EPSG32620_R232_67.npy"),
        ("data/Amazon_Images/21_07_2017_image_R232_67_RO.npy", "data/Amazon_References/REFERENCE_2017_EPSG32620_R232_67_RO.npy")
    ],
    "PA": [
        ("data/Amazon_PA_Images/02_08_2016_image_R225_62_PA.npy", "data/Amazon_References/PAST_REFERENCE_FROM_1988_2017_EPSG4674_R225_62.npy"),
        ("data/Amazon_PA_Images/20_07_2017_image_R225_62_PA.npy", "data/Amazon_References/REFERENCE_2017_EPSG4674_R225_62_PA.npy")
    ],
}

def run_uncertainty_analysis(ckpt_path, target_domain="RO", output_dir="figures"):
    os.makedirs(output_dir, exist_ok=True)
    
    # Load model
    model = DeforestationSOTA(in_channels=14, num_classes=2).to(device)
    model.load_state_dict(torch.load(ckpt_path, map_location=device))
    model.eval()
    print(f"Loaded checkpoint: {ckpt_path}")
    
    # Load target dataset
    target_pairs = DOMAIN_DATA[target_domain]
    dataset = DeforestationDataset(data_pairs=target_pairs, domain=f"Target_{target_domain}", is_source=False)
    loader = DataLoader(dataset, batch_size=256, shuffle=False, num_workers=4, pin_memory=True)
    
    # Collect predictions and uncertainty
    all_correct = []
    all_uncertainty = []
    all_confidence = []
    all_gt = []
    all_pred = []
    
    with torch.no_grad():
        for inputs, targets, _ in loader:
            inputs = inputs.to(device)
            evidence = model(inputs)
            
            alpha = evidence + 1.0
            S = torch.sum(alpha, dim=1, keepdim=True)  # [B, 1, H, W]
            belief = evidence / S  # [B, 2, H, W]
            uncertainty = (2.0 / S).squeeze(1)  # [B, H, W] — epistemic uncertainty
            
            confs, preds = torch.max(belief, dim=1)  # [B, H, W]
            gt = targets  # [B, H, W]
            correct = (preds.cpu() == gt).float()
            
            all_correct.extend(correct.numpy().flatten())
            all_uncertainty.extend(uncertainty.cpu().numpy().flatten())
            all_confidence.extend(confs.cpu().numpy().flatten())
            all_gt.extend(gt.numpy().flatten())
            all_pred.extend(preds.cpu().numpy().flatten())
    
    all_correct = np.array(all_correct)
    all_uncertainty = np.array(all_uncertainty)
    all_confidence = np.array(all_confidence)
    all_gt = np.array(all_gt)
    all_pred = np.array(all_pred)
    
    # ---- Analysis 1: Uncertainty vs Correctness ----
    correct_unc = all_uncertainty[all_correct == 1]
    incorrect_unc = all_uncertainty[all_correct == 0]
    
    print(f"\n{'='*50}")
    print(f"  UNCERTAINTY ANALYSIS — {target_domain} Domain")
    print(f"{'='*50}")
    print(f"  Total pixels evaluated: {len(all_correct):,}")
    print(f"  Correct predictions: {int(all_correct.sum()):,} ({all_correct.mean()*100:.1f}%)")
    print(f"  Incorrect predictions: {int((1-all_correct).sum()):,} ({(1-all_correct).mean()*100:.1f}%)")
    print(f"\n  Mean uncertainty (correct):   {correct_unc.mean():.4f}")
    print(f"  Mean uncertainty (incorrect): {incorrect_unc.mean():.4f}")
    print(f"  Ratio (incorrect/correct):    {incorrect_unc.mean()/correct_unc.mean():.2f}x")
    
    # ---- Analysis 2: Uncertainty by class ----
    bg_mask = all_gt == 0
    def_mask = all_gt == 1
    print(f"\n  Uncertainty on forest pixels:       {all_uncertainty[bg_mask].mean():.4f}")
    print(f"  Uncertainty on deforestation pixels: {all_uncertainty[def_mask].mean():.4f}")
    
    # ---- Analysis 3: Calibration bins ----
    print(f"\n  {'Conf Bin':<15} {'Accuracy':<12} {'Uncertainty':<14} {'Count':<10}")
    print(f"  {'-'*50}")
    bins = [(0.5, 0.6), (0.6, 0.7), (0.7, 0.8), (0.8, 0.9), (0.9, 1.0)]
    cal_accs, cal_confs, cal_uncs = [], [], []
    for lo, hi in bins:
        mask = (all_confidence >= lo) & (all_confidence < hi)
        if mask.sum() > 0:
            acc = all_correct[mask].mean() * 100
            unc = all_uncertainty[mask].mean()
            cnt = mask.sum()
            print(f"  [{lo:.1f}, {hi:.1f})     {acc:>6.1f}%     {unc:>8.4f}       {cnt:>8,}")
            cal_accs.append(acc)
            cal_confs.append((lo+hi)/2 * 100)
            cal_uncs.append(unc)
    
    # ---- Figure 6: Uncertainty Distribution ----
    fig, axes = plt.subplots(1, 3, figsize=(18, 5))
    
    # Panel 1: Histogram
    axes[0].hist(correct_unc, bins=50, alpha=0.7, color='#7ee787', label='Correct', density=True)
    axes[0].hist(incorrect_unc, bins=50, alpha=0.7, color='#f78166', label='Incorrect', density=True)
    axes[0].set_xlabel('Epistemic Uncertainty')
    axes[0].set_ylabel('Density')
    axes[0].set_title('Uncertainty Distribution', fontsize=13, fontweight='bold', color='#58d4f0')
    axes[0].legend(facecolor='#161b22', edgecolor='#30363d')
    axes[0].grid(True, alpha=0.3)
    
    # Panel 2: Calibration curve
    if cal_accs:
        axes[1].plot(cal_confs, cal_accs, 'o-', color='#58a6ff', linewidth=2, markersize=8, label='Model')
        axes[1].plot([50, 100], [50, 100], '--', color='#8b949e', label='Perfect calibration')
        axes[1].set_xlabel('Confidence (%)')
        axes[1].set_ylabel('Accuracy (%)')
        axes[1].set_title('Calibration Curve', fontsize=13, fontweight='bold', color='#58d4f0')
        axes[1].legend(facecolor='#161b22', edgecolor='#30363d')
        axes[1].grid(True, alpha=0.3)
    
    # Panel 3: Uncertainty vs confidence scatter
    sample_idx = np.random.choice(len(all_uncertainty), min(10000, len(all_uncertainty)), replace=False)
    colors = ['#7ee787' if c == 1 else '#f78166' for c in all_correct[sample_idx]]
    axes[2].scatter(all_confidence[sample_idx], all_uncertainty[sample_idx], c=colors, alpha=0.15, s=1)
    axes[2].set_xlabel('Prediction Confidence')
    axes[2].set_ylabel('Epistemic Uncertainty')
    axes[2].set_title('Confidence vs Uncertainty', fontsize=13, fontweight='bold', color='#58d4f0')
    axes[2].grid(True, alpha=0.3)
    
    plt.tight_layout()
    fig_path = os.path.join(output_dir, "fig6_uncertainty_analysis.png")
    plt.savefig(fig_path, dpi=200, facecolor='#0d1117')
    plt.close()
    print(f"\n✅ Figure 6 saved to {fig_path}")
    
    # Save CSV
    csv_path = os.path.join(output_dir, "uncertainty_stats.csv")
    with open(csv_path, 'w', newline='') as f:
        w = csv.writer(f)
        w.writerow(["metric", "value"])
        w.writerow(["total_pixels", len(all_correct)])
        w.writerow(["accuracy", all_correct.mean()])
        w.writerow(["mean_unc_correct", correct_unc.mean()])
        w.writerow(["mean_unc_incorrect", incorrect_unc.mean()])
        w.writerow(["unc_ratio", incorrect_unc.mean()/correct_unc.mean()])
        w.writerow(["unc_forest", all_uncertainty[bg_mask].mean()])
        w.writerow(["unc_deforestation", all_uncertainty[def_mask].mean()])
    print(f"✅ Stats saved to {csv_path}")

if __name__ == "__main__":
    # Use the best ablation model (FDA-only, best F1)
    ckpt = "checkpoints/ablation_fda_only_MA_to_RO_seed42/best_model.pt"
    if not os.path.exists(ckpt):
        # Fallback to full model
        ckpt = "checkpoints/full_MA_to_RO_seed42/best_model.pt"
    run_uncertainty_analysis(ckpt, target_domain="RO")
