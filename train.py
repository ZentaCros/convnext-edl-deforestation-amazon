import os
import torch
import torch.nn.functional as F
import numpy as np
import matplotlib.pyplot as plt
import csv
import argparse
from torch.utils.data import DataLoader
from sklearn.metrics import f1_score, precision_score, recall_score

from utils import log_change
from dataset import DeforestationDataset
from models import DeforestationSOTA
from loss import weighted_edl_loss

import warnings
warnings.filterwarnings("ignore")

device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')

from matplotlib.colors import ListedColormap
import matplotlib
matplotlib.rcParams['savefig.facecolor'] = '#0d1117'

def save_visual_outputs(original_img, gt_mask, pred_prob, uncertainty, epoch, batch_idx, results_dir,
                        title="ConvNeXt Hybrid + Evidential Deep Learning  |  MA -> RO Self-Training"):
    """
    Generates a 1x4 dark-themed panel:
    Satellite Image (RGB) | Ground Truth overlay | Model Prediction overlay | Uncertainty Heatmap
    GT and Prediction show the REAL satellite image behind with red highlights for deforestation.
    """
    # --- Extract data from first sample in batch ---
    # True-color RGB composite: Landsat-8 Band4=Red, Band3=Green, Band2=Blue
    raw_rgb = original_img[0, [3, 2, 1]].detach().cpu().numpy().transpose(1, 2, 0)  # [H,W,3]
    for c in range(3):
        cmin, cmax = raw_rgb[:,:,c].min(), raw_rgb[:,:,c].max()
        if cmax > cmin:
            raw_rgb[:,:,c] = (raw_rgb[:,:,c] - cmin) / (cmax - cmin)
        else:
            raw_rgb[:,:,c] = 0.0
    vis_rgb = np.clip(raw_rgb, 0, 1)

    gt = gt_mask[0].detach().cpu().numpy()
    prob_def = pred_prob[0, 1].detach().cpu().numpy()
    unc = uncertainty[0].detach().cpu().numpy()
    pred_binary = (prob_def >= 0.5).astype(np.uint8)

    # Build overlays: real satellite image with deforestation highlighted in red
    def make_satellite_overlay(rgb, mask):
        """Overlay deforestation mask on real satellite image.
        Forest pixels: tinted slightly green to enhance vegetation visibility.
        Deforestation pixels: bright red highlight."""
        overlay = rgb.copy()
        # Tint forest pixels slightly greener for clarity
        forest = mask == 0
        overlay[forest, 0] *= 0.7   # reduce red
        overlay[forest, 1] = np.clip(overlay[forest, 1] * 1.3, 0, 1)  # boost green
        overlay[forest, 2] *= 0.7   # reduce blue
        # Paint deforestation pixels bright red
        defor = mask == 1
        overlay[defor] = [0.9, 0.1, 0.05]
        return overlay

    gt_overlay = make_satellite_overlay(vis_rgb, gt)
    pred_overlay = make_satellite_overlay(vis_rgb, pred_binary)

    # --- Dark-themed 1x4 panel ---
    fig, axes = plt.subplots(1, 4, figsize=(24, 5), facecolor='#0d1117')
    fig.suptitle(title, fontsize=14, fontweight='bold', color='#58d4f0', y=0.97)

    panel_data = [
        ('Satellite Image (RGB)', vis_rgb),
        ('Ground Truth', gt_overlay),
        ('Model Prediction', pred_overlay),
    ]

    for i, (ptitle, pimg) in enumerate(panel_data):
        axes[i].imshow(pimg, interpolation='nearest')
        axes[i].set_title(ptitle, fontsize=11, fontweight='bold', color='#58d4f0', pad=8)
        axes[i].axis('off')
        axes[i].set_facecolor('#0d1117')

    # Uncertainty heatmap with colorbar
    im_unc = axes[3].imshow(unc, cmap='coolwarm', vmin=unc.min(), vmax=unc.max(), interpolation='nearest')
    axes[3].set_title('Uncertainty Heatmap', fontsize=11, fontweight='bold', color='#58d4f0', pad=8)
    axes[3].axis('off')
    axes[3].set_facecolor('#0d1117')
    cbar = fig.colorbar(im_unc, ax=axes[3], fraction=0.046, pad=0.04)
    cbar.ax.yaxis.set_tick_params(color='white')
    cbar.outline.set_edgecolor('#333333')
    plt.setp(plt.getp(cbar.ax.axes, 'yticklabels'), color='white', fontsize=8)
    cbar.set_label('Uncertainty', color='#58d4f0', fontsize=9)

    plt.tight_layout(rect=[0, 0, 1, 0.93])
    save_path = os.path.join(results_dir, f"epoch_{epoch}_batch_{batch_idx}_visuals.png")
    plt.savefig(save_path, dpi=200, facecolor='#0d1117', edgecolor='none')
    plt.close()
    log_change(f"Saved 1x4 dark-themed visual panel to {save_path}", "VISUALS")

import random

def seed_everything(seed=42):
    random.seed(seed)
    os.environ['PYTHONHASHSEED'] = str(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    # Ensure deterministic execution
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False

def main(args):
    seed_everything(args.seed)
    log_change(f"Strict reproducible seeds fixed at {args.seed}.", "SETUP")
    log_change(f"Starting Training Run on Device: {device}.", "TRAIN")
    
    # [Background, Deforestation]
    class_w = [0.8, 1.2]
    log_change(f"Weighted EDL initiated with weights: {class_w}", "TRAIN")

    # --- Configurable Domain Pair Mapping ---
    DOMAIN_DATA = {
        "MA": {
            "name": "Cerrado_MA",
            "pairs": [
                ("data/Cerrado_Images/18_08_2017_image_R220_63_MA.npy", "data/Cerrado_References/PAST_REFERENCE_FOR_2018_EPSG4674_R220_63_MA.npy"),
                ("data/Cerrado_Images/21_08_2018_image_R220_63_MA.npy", "data/Cerrado_References/REFERENCE_2018_EPSG4674_R220_63_MA.npy")
            ]
        },
        "RO": {
            "name": "Amazon_RO",
            "pairs": [
                ("data/Amazon_Images/18_07_2016_image_R232_67_RO.npy", "data/Amazon_References/PAST_REFERENCE_FROM_1988_2017_EPSG32620_R232_67.npy"),
                ("data/Amazon_Images/21_07_2017_image_R232_67_RO.npy", "data/Amazon_References/REFERENCE_2017_EPSG32620_R232_67_RO.npy")
            ]
        },
        "PA": {
            "name": "Amazon_PA",
            "pairs": [
                ("data/Amazon_PA_Images/02_08_2016_image_R225_62_PA.npy", "data/Amazon_References/PAST_REFERENCE_FROM_1988_2017_EPSG4674_R225_62.npy"),
                ("data/Amazon_PA_Images/20_07_2017_image_R225_62_PA.npy", "data/Amazon_References/REFERENCE_2017_EPSG4674_R225_62_PA.npy")
            ]
        }
    }

    src_key = args.source_domain.upper()
    tgt_key = args.target_domain.upper()
    source_pairs = DOMAIN_DATA[src_key]["pairs"]
    target_pairs = DOMAIN_DATA[tgt_key]["pairs"]
    source_name = DOMAIN_DATA[src_key]["name"]
    target_name = DOMAIN_DATA[tgt_key]["name"]

    # Experiment-specific output directories
    exp_tag = f"{src_key}_to_{tgt_key}_seed{args.seed}"
    if args.experiment_name != "default":
        exp_tag = f"{args.experiment_name}_{exp_tag}"
    results_dir = os.path.join("results", exp_tag)
    ckpt_dir = os.path.join("checkpoints", exp_tag)
    os.makedirs(results_dir, exist_ok=True)
    os.makedirs(ckpt_dir, exist_ok=True)
    csv_log_path = os.path.join(results_dir, "metrics.csv")
    log_change(f"Experiment: {exp_tag} | Source: {source_name} -> Target: {target_name}", "TRAIN")
    
    # Initialize CSV
    with open(csv_log_path, mode='w', newline='') as file:
        writer = csv.writer(file)
        writer.writerow(["Epoch", "Train Loss", "Val F1_Score", "Val Precision", "Val Recall"])

    # Preload target images for FDA Style Transfer
    target_pool_patches = []
    if args.use_fda:
        log_change("Loading Target Images and extracting patches into FDA Pool...", "DATA")
        for img_path, _ in target_pairs:
            img = np.load(img_path)
            if img.shape[-1] < 20: 
                img = np.transpose(img, (2, 0, 1))
            
            C, H, W = img.shape
            if C == 7:
                img = np.concatenate([img, img], axis=0)
                
            patch_sz = 64
            for i in range(0, H - patch_sz + 1, patch_sz):
                for j in range(0, W - patch_sz + 1, patch_sz):
                    target_pool_patches.append(img[:, i:i+patch_sz, j:j+patch_sz])
                    
    train_dataset = DeforestationDataset(
        data_pairs=source_pairs, 
        domain=source_name, 
        is_source=True, 
        apply_fda=args.use_fda, 
        target_img_pool=target_pool_patches,
        beta=args.fda_beta
    )
    
    val_dataset = DeforestationDataset(
        data_pairs=target_pairs, 
        domain=target_name, 
        is_source=False
    )
    
    train_loader = DataLoader(
        train_dataset, 
        batch_size=args.batch_size, 
        shuffle=True, 
        num_workers=8, 
        pin_memory=True
    )
    val_loader = DataLoader(
        val_dataset, 
        batch_size=args.batch_size, 
        shuffle=False, 
        num_workers=8, 
        pin_memory=True
    )
    
    model = DeforestationSOTA(in_channels=14, num_classes=2).to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=1e-4)
    scaler = torch.cuda.amp.GradScaler() 
    
    log_change("Initialized DeforestationSOTA and AMP Scaler.", "TRAIN")
    
    best_f1 = 0.0
    for epoch in range(1, args.epochs + 1):
        model.train()
        epoch_loss = 0.0
        
        last_original_imgs = None
        for batch_idx, (inputs, targets, original_imgs) in enumerate(train_loader):
            inputs, targets = inputs.to(device), targets.to(device)
            last_original_imgs = original_imgs.to(device)
            optimizer.zero_grad()
            
            # Run model in full FP32 Precision (disabling AMP) to maximize GPU memory footprint
            evidence = model(inputs) 
            
            loss = weighted_edl_loss(
                output=evidence, 
                target=targets, 
                epoch_num=epoch, 
                num_classes=2, 
                annealing_step=10, 
                class_weights=class_w,
                device=device
            )
            
            scaler.scale(loss).backward()
            scaler.step(optimizer)
            scaler.update()
            
            epoch_loss += loss.item()
            
            # Visualization hook (e.g. at the end of every epoch)
            if batch_idx == len(train_loader) - 1:
                alpha = evidence + 1.0
                S = torch.sum(alpha, dim=1, keepdim=True)
                belief = evidence / S
                uncertainty = 2.0 / S # Epistemic uncertainty = K / S
                
                save_visual_outputs(
                    original_img=last_original_imgs,
                    gt_mask=targets, 
                    pred_prob=belief,
                    uncertainty=uncertainty.squeeze(1),
                    epoch=epoch,
                    batch_idx=batch_idx,
                    results_dir=results_dir
                )
                
        avg_loss = epoch_loss / len(train_loader)
        
        # Validation Loop -> Phase 2 (Target Adaptation via LSCD-TTA) & Phase 3 (Prototype SFDA)
        
        # 1. TTA: Set model to eval FIRST, then explicitly set BatchNorms to train()
        model.eval()
        for module in model.modules():
            if isinstance(module, torch.nn.BatchNorm2d):
                module.train() # Force Batch Norm to update statistics on the Target domain
                
        all_preds, all_targets = [], []
        
        # Accumulators for Phase 3 Prototypes
        feat_sum_bg = torch.zeros(1, device=device)
        feat_sum_def = torch.zeros(1, device=device)
        count_bg = 0
        count_def = 0
        prototype_bg = None
        prototype_def = None
        
        # We'll need a two-pass mechanism for ProSFDA. 
        # Pass 1: Extract features, find high-confidence predictions, and build Prototypes.
        log_change(f"[Phase 2/3] Executing TTA and Prototype Extraction on Target Domain...", "EVAL")
        
        with torch.no_grad():
            for val_inputs, val_targets, _ in val_loader:
                val_inputs = val_inputs.to(device)
                # Fetch evidence AND the deep latent features ([B, C, H, W])
                # Running without AMP BF16 to fill VRAM
                evidence, features = model(val_inputs, return_features=True)
                     
                alpha = evidence + 1.0
                S = torch.sum(alpha, dim=1, keepdim=True)
                belief = evidence / S # [B, 2, H, W]
                
                # High Confidence Thresholding (e.g. > 0.90) for Prototype construction
                confs, preds = torch.max(belief, dim=1) # [B, H, W]
                
                high_conf_bg = (preds == 0) & (confs > 0.90)
                high_conf_def = (preds == 1) & (confs > 0.90)
                
                # Aggregate features for Prototypes
                if high_conf_bg.any():
                    # feat: [B, C, H, W] -> permute -> [B, H, W, C]
                    feat_bg = features.permute(0, 2, 3, 1)[high_conf_bg] # [N_pixels, C]
                    if type(feat_sum_bg) == torch.Tensor and feat_sum_bg.dim() == 1:
                        feat_sum_bg = torch.zeros(feat_bg.shape[1], device=device, dtype=torch.float32)
                    feat_sum_bg += feat_bg.float().sum(dim=0)
                    count_bg += feat_bg.shape[0]
                    
                if high_conf_def.any():
                    feat_def = features.permute(0, 2, 3, 1)[high_conf_def]
                    if type(feat_sum_def) == torch.Tensor and feat_sum_def.dim() == 1:
                        feat_sum_def = torch.zeros(feat_def.shape[1], device=device, dtype=torch.float32)
                    feat_sum_def += feat_def.float().sum(dim=0)
                    count_def += feat_def.shape[0]

        if not args.no_prosfda and count_bg > 0 and count_def > 0:
            prototype_bg = feat_sum_bg / count_bg
            prototype_def = feat_sum_def / count_def
            prototype_bg = F.normalize(prototype_bg, p=2, dim=0)
            prototype_def = F.normalize(prototype_def, p=2, dim=0)
            log_change(f"[Phase 3] Built ProSFDA Prototypes from {count_bg} BG and {count_def} Deforestation pixels.", "EVAL")
        else:
            prototype_bg = None
            prototype_def = None
            if args.no_prosfda:
                log_change(f"[Phase 3] ProSFDA DISABLED by --no_prosfda flag.", "ABLATION")
            else:
                log_change(f"[Phase 3] Skipping filtering - Insufficient confident pixels (BG: {count_bg}, DEF: {count_def}).", "WARNING")

        # Pass 2: Filter Pseudo-Labels using Cosine Similarity against Prototypes
        with torch.no_grad():
            for val_inputs, val_targets, _ in val_loader:
                val_inputs, val_targets = val_inputs.to(device), val_targets.to(device)
                # Running without AMP BF16 to fill VRAM
                evidence, features = model(val_inputs, return_features=True)
                     
                alpha = evidence + 1.0
                S = torch.sum(alpha, dim=1, keepdim=True)
                belief = evidence / S
                confs, preds = torch.max(belief, dim=1)
                
                # Apply ProSFDA filter
                filtered_pseudo_labels = preds.clone()
                if prototype_bg is not None and prototype_def is not None:
                    # Normalize pixel features: [B, C, H, W] -> [B, H, W, C]
                    feat_norm = F.normalize(features.permute(0, 2, 3, 1).float(), p=2, dim=-1)
                    
                    # Compute Cosine Similarity (dot product of L2 normalized vectors)
                    sim_bg = torch.matmul(feat_norm, prototype_bg) # [B, H, W]
                    sim_def = torch.matmul(feat_norm, prototype_def) # [B, H, W]
                    
                    # Mask 1: Is the pixel structurally closer to the background prototype?
                    struct_is_bg = sim_bg > sim_def
                    
                    # Mask 2: Filter out predictions that contradict their structural prototype
                    contradicts_bg = (preds == 0) & (~struct_is_bg)
                    contradicts_def = (preds == 1) & (struct_is_bg)
                    noise_mask = contradicts_bg | contradicts_def
                    filtered_pseudo_labels[noise_mask] = -1 # Ignore index

                targs = val_targets.cpu().numpy().flatten()
                
                # For validation metric reporting, we only evaluate on standard un-filtered predictions
                # to measure absolute alignment with Ground Truth
                all_preds.extend(preds.cpu().numpy().flatten())
                all_targets.extend(targs)
                
                # ---------- PHASE 4: SELF-TRAINING ----------
                if not args.no_self_training:
                    model.train()
                    optimizer.zero_grad()
                    evidence_st = model(val_inputs)
                    st_loss = weighted_edl_loss(
                        output=evidence_st,
                        target=filtered_pseudo_labels,
                        epoch_num=epoch,
                        num_classes=2,
                        annealing_step=10,
                        class_weights=class_w,
                        ignore_index=-1,
                        device=device
                    )
                    if st_loss.requires_grad and st_loss.item() > 0.0:
                         scaler.scale(st_loss).backward()
                         scaler.step(optimizer)
                         scaler.update()
                    model.eval()
                # --------------------------------------------
                
        val_f1 = f1_score(all_targets, all_preds, average='macro', zero_division=0)
        val_p = precision_score(all_targets, all_preds, average='macro', zero_division=0)
        val_r = recall_score(all_targets, all_preds, average='macro', zero_division=0)
        
        # Log to CSV
        with open(csv_log_path, mode='a', newline='') as file:
            writer = csv.writer(file)
            writer.writerow([epoch, avg_loss, val_f1, val_p, val_r])
            
        msg = f"Epoch [{epoch}/{args.epochs}] Loss: {avg_loss:.4f} | Target F1: {val_f1:.4f} P: {val_p:.4f} R: {val_r:.4f}"
        log_change(msg, "EVAL")
        
        # Checkpoint
        if val_f1 > best_f1:
            best_f1 = val_f1
            ckpt_path = os.path.join(ckpt_dir, "best_model.pt")
            torch.save(model.state_dict(), ckpt_path)
            log_change(f"New Best F1: {val_f1:.4f}! Saved to {ckpt_path}", "CHECKPOINT")
    
    # Save final summary
    summary_path = os.path.join(results_dir, "final_summary.csv")
    with open(summary_path, mode='w', newline='') as f:
        w = csv.writer(f)
        w.writerow(["experiment", "best_f1", "source", "target", "seed", "epochs"])
        w.writerow([exp_tag, best_f1, src_key, tgt_key, args.seed, args.epochs])
    log_change(f"Training complete. Best F1: {best_f1:.4f}", "DONE")

if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--source_domain", type=str, default="MA", choices=["MA", "RO", "PA"])
    parser.add_argument("--target_domain", type=str, default="RO", choices=["MA", "RO", "PA"])
    parser.add_argument("--epochs", type=int, default=50)
    parser.add_argument("--batch_size", type=int, default=64)
    parser.add_argument("--lr", type=float, default=1e-4)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--experiment_name", type=str, default="default")
    parser.add_argument("--use_fda", action="store_true", help="Enable Fourier Domain Adaptation")
    parser.add_argument("--fda_beta", type=float, default=0.01)
    parser.add_argument("--no_prosfda", action="store_true", help="Disable ProSFDA prototype filtering")
    parser.add_argument("--no_self_training", action="store_true", help="Disable Phase 4 self-training")
    parser.add_argument("--loss_type", type=str, default="edl", choices=["edl", "ce"], help="Loss function type")
    args = parser.parse_args()
    main(args)
