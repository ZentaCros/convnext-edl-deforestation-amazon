import os
import torch
from torch.utils.data import Dataset
import numpy as np
import random
from utils import log_change

def extract_amp_spectrum(img_np):
    # FFT -> Extract Amplitude and Phase across the last two dimensions (H, W)
    fft = np.fft.fft2(img_np, axes=(-2, -1))
    fft_shift = np.fft.fftshift(fft, axes=(-2, -1))
    amp = np.abs(fft_shift)
    pha = np.angle(fft_shift)
    return amp, pha

def fda_source_to_target(src_img, trg_img, beta=0.01):
    """
    Swaps low-frequency amplitude from trg_img into src_img.
    Critically, this loops over or broadcasts across all 14 channels independently. 
    Expects arrays of shape [C, H, W]
    """
    # 1. Compute FFT of both images
    fft_src = np.fft.fft2(src_img, axes=(-2, -1))
    fft_trg = np.fft.fft2(trg_img, axes=(-2, -1))
    
    # 2. Shift zero frequency to center
    fft_src_shift = np.fft.fftshift(fft_src, axes=(-2, -1))
    fft_trg_shift = np.fft.fftshift(fft_trg, axes=(-2, -1))

    # 3. Extract amplitude and phase
    amp_src, pha_src = np.abs(fft_src_shift), np.angle(fft_src_shift)
    amp_trg, _ = np.abs(fft_trg_shift), np.angle(fft_trg_shift)

    # 4. Mask: Replace the center (low frequencies) of source amplitude with target
    C, H, W = src_img.shape
    b_h, b_w = int(H * beta), int(W * beta)
    c_h, c_w = H // 2, W // 2
    
    amp_src_styled = np.copy(amp_src)
    
    # Swap the low frequency center square across ALL 14 channels
    if b_h > 0 and b_w > 0:
        amp_src_styled[:, c_h - b_h:c_h + b_h, c_w - b_w:c_w + b_w] = amp_trg[:, c_h - b_h:c_h + b_h, c_w - b_w:c_w + b_w]
    
    # 5. Reconstruct FFT from modified amplitude and original phase
    fft_src_styled_shift = amp_src_styled * np.exp(1j * pha_src)
    
    # 6. Inverse FFT shift & Inverse FFT
    fft_src_styled = np.fft.ifftshift(fft_src_styled_shift, axes=(-2, -1))
    src_styled_img = np.fft.ifft2(fft_src_styled, axes=(-2, -1))
    
    return np.real(src_styled_img).astype(np.float32)

class DeforestationDataset(Dataset):
    def __init__(self, data_pairs, domain, is_source=True, apply_fda=False, target_img_pool=None, beta=0.01, patch_size=64, transform=None):
        self.data_pairs = data_pairs # List of (img_path, ref_path) tuples
        self.domain = domain
        self.is_source = is_source
        self.apply_fda = apply_fda
        self.beta = beta
        self.patch_size = int(patch_size)
        self.transform = transform
        self.patches = []
        self.labels = []
        self.target_img_pool = target_img_pool if target_img_pool is not None else []

        log_change(f"[{domain}] Parsing {len(data_pairs)} Image-Reference Pairs...", "DATA")
        
        for img_path, ref_path in data_pairs:
            # 1. Load Image
            img = np.load(img_path) 
            
            # Legacy TF Arrays are ~[1700, 1440, C] or [C, H, W]
            # Convert to [C, H, W]
            if img.shape[-1] < 20: # Usually 7 or 14 channels
                img = np.transpose(img, (2, 0, 1))
                
            C, H, W = img.shape
            
            # Zero-pad or replicate if the input channel dimension is exactly 7
            if C == 7:
                log_change(f"[{domain}] Warning: Array {img_path} has 7 channels. Replicating channels to match the 14-Channel CNN Stem.", "WARNING")
                # Stack to create 14 channels
                img = np.concatenate([img, img], axis=0)
            elif C != 14:
                log_change(f"[{domain}] Critical Error: Array {img_path} has {C} channels instead of 14.", "WARNING")
            
            # 2. Load Reference
            if ref_path is not None and os.path.exists(ref_path):
                ref = np.load(ref_path)
            else:
                log_change(f"[{domain}] Missing Reference {ref_path}. Using Blank Mask.", "WARNING")
                ref = np.zeros(img.shape[1:], dtype=np.int64)

            # Spatial Alignment (Trim margins if they mismatch by a few pixels)
            C, H, W = img.shape
            rH, rW = ref.shape
            min_H, min_W = min(H, rH), min(W, rW)
            img = img[:, :min_H, :min_W]
            ref = ref[:min_H, :min_W]

            # 3. Extract 64x64 non-overlapping patches
            for i in range(0, min_H - self.patch_size + 1, self.patch_size):
                for j in range(0, min_W - self.patch_size + 1, self.patch_size):
                    patch_img = img[:, i:i+self.patch_size, j:j+self.patch_size]
                    patch_ref = ref[i:i+self.patch_size, j:j+self.patch_size]
                    self.patches.append(patch_img)
                    self.labels.append(patch_ref)
                    
        self.num_samples = len(self.patches)
        log_change(f"[{domain}] Extracted {self.num_samples} valid {self.patch_size}x{self.patch_size} patches.", "DATA")

    def __len__(self):
        return self.num_samples

    def __getitem__(self, idx):
        original_img = self.patches[idx].copy()  # Pre-FDA copy for visualization
        img = self.patches[idx]
        label = self.labels[idx]
        
        # Apply FDA Style Transfer 
        if self.is_source and self.apply_fda and len(self.target_img_pool) > 0:
            target_idx = random.randint(0, len(self.target_img_pool) - 1)
            trg_img = self.target_img_pool[target_idx]
            img = fda_source_to_target(img, trg_img, self.beta)
            
        if self.transform:
             img, label = self.transform(img, label)
             
        return torch.from_numpy(img).float(), torch.from_numpy(label).long(), torch.from_numpy(original_img).float()
