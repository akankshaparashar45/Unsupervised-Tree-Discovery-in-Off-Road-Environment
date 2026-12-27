#!/usr/bin/env python3
"""
inference_viz.py (MaskCut ALWAYS runs; default maskcut-iters=1)

Generates SVG visualizations for:
  1) ViT attention focus (CLS -> patch attention, last layer)
  2) ViT feature-focus (feature energy / L2 norm per patch)
  3) MaskCut diagnostics (affinity stats + 2nd smallest eigenvector + PCA maps + overlays)
  4) MaskCut outputs (bipartitions + eigenvectors) for user-controlled iterations

No changes required in your existing dino.py / maskcut.py / demo.py.
"""

import os
import argparse
import numpy as np
import torch
import torch.nn.functional as F
import matplotlib.pyplot as plt
from PIL import Image
from scipy.linalg import eigh
from torchvision import transforms

import dino
from utils_exif import load_rgb_upright  # EXIF-safe loader


ToTensor = transforms.Compose([
    transforms.ToTensor(),
    transforms.Normalize((0.485, 0.456, 0.406),
                         (0.229, 0.224, 0.225)),
])


# ----------------------------
# SVG helpers
# ----------------------------
def save_svg_img(arr, out_path, cmap=None, title=None, vmin=None, vmax=None):
    plt.figure(figsize=(6, 6))
    plt.axis("off")
    if cmap is None:
        plt.imshow(arr)
    else:
        plt.imshow(arr, cmap=cmap, vmin=vmin, vmax=vmax)
    if title:
        plt.title(title)
    plt.savefig(out_path, format="svg", bbox_inches="tight", pad_inches=0)
    plt.close()


def save_svg_hist(values, out_path, bins=80, title=None, log_y=True):
    values = np.asarray(values).ravel()
    values = values[np.isfinite(values)]
    plt.figure(figsize=(6, 4))
    plt.hist(values, bins=bins)
    if log_y:
        plt.yscale("log")
    if title:
        plt.title(title)
    plt.tight_layout()
    plt.savefig(out_path, format="svg", bbox_inches="tight", pad_inches=0)
    plt.close()


def normalize01(x, eps=1e-8):
    x = x.astype(np.float32)
    x = x - x.min()
    x = x / (x.max() + eps)
    return x


def overlay_heat_on_rgb(img_u8, heat01, alpha=0.55, cmap="viridis"):
    base = img_u8.astype(np.float32) / 255.0
    heat_rgb = plt.get_cmap(cmap)(heat01)[..., :3].astype(np.float32)
    out = (1 - alpha) * base + alpha * heat_rgb
    out = np.clip(out, 0, 1)
    return (out * 255).astype(np.uint8)


def overlay_binary_mask(img_u8, mask01, alpha=0.6, color=(0, 255, 0)):
    out = img_u8.copy()
    m = mask01 > 0.5
    if not np.any(m):
        return out
    col = np.array(color, dtype=np.float32)
    out[m] = (out[m].astype(np.float32) * (1 - alpha) + col * alpha).astype(np.uint8)
    return out


# ----------------------------
# PCA (no sklearn)
# ----------------------------
def pca_numpy(X, k=3):
    X = X.astype(np.float32)
    X = X - X.mean(axis=0, keepdims=True)
    U, S, _ = np.linalg.svd(X, full_matrices=False)
    return U[:, :k] * S[:k]


def pca_to_rgb01(pca3, dims_hw):
    h, w = dims_hw
    rgb = pca3.reshape(h, w, 3).astype(np.float32)
    out = np.zeros_like(rgb, dtype=np.float32)
    for c in range(3):
        out[..., c] = normalize01(rgb[..., c])
    return out


# ----------------------------
# Affinity + eigenvector
# ----------------------------
def get_affinity_matrix(feats_cn, tau, eps=1e-5):
    feats_cn = F.normalize(feats_cn, p=2, dim=0)
    A = (feats_cn.t() @ feats_cn).detach().cpu().numpy()
    A = A > tau
    A = np.where(A.astype(float) == 0, eps, A)
    d_i = np.sum(A, axis=1)
    D = np.diag(d_i)
    return A, D


def second_smallest_eigenvector(A, D):
    _, eigenvectors = eigh(D - A, D, subset_by_index=[1, 2])
    return eigenvectors[:, 0].astype(np.float32)


# ----------------------------
# ViT focus (attention)
# ----------------------------
@torch.no_grad()
def get_cls_attention_map(vitfeat_model, x, patch_size):
    attn = vitfeat_model.model.get_last_selfattention(x)  # (B, heads, tokens, tokens)
    attn = attn[0]  # (heads, tokens, tokens)

    cls_to_patch = attn[:, 0, 1:]      # (heads, num_patches)
    m = cls_to_patch.mean(dim=0)       # (num_patches,)

    H, W = x.shape[-2], x.shape[-1]
    h_p, w_p = H // patch_size, W // patch_size
    m = m.reshape(h_p, w_p).float()

    m = m - m.min()
    m = m / (m.max() + 1e-8)
    return m.detach().cpu().numpy()


def load_vitfeat(vit_arch, vit_feat, patch_size, pretrain_path, cpu=False):
    feat_dim = 768 if vit_arch == "base" else 384
    model = dino.ViTFeat(pretrain_path, feat_dim, vit_arch, vit_feat, patch_size)
    model.eval()
    if (not cpu) and torch.cuda.is_available():
        model.cuda()
    return model


def default_dino_url(vit_arch, patch_size):
    if vit_arch == "base" and patch_size == 8:
        return "https://dl.fbaipublicfiles.com/dino/dino_vitbase8_pretrain/dino_vitbase8_pretrain.pth"
    if vit_arch == "small" and patch_size == 8:
        return "https://dl.fbaipublicfiles.com/dino/dino_deitsmall8_300ep_pretrain/dino_deitsmall8_300ep_pretrain.pth"
    if vit_arch == "base" and patch_size == 16:
        return "https://dl.fbaipublicfiles.com/dino/dino_vitbase16_pretrain/dino_vitbase16_pretrain.pth"
    if vit_arch == "small" and patch_size == 16:
        return "https://dl.fbaipublicfiles.com/dino/dino_deitsmall16_300ep_pretrain/dino_deitsmall16_300ep_pretrain.pth"
    raise ValueError("Unsupported vit_arch/patch_size combination.")


# ----------------------------
# MaskCut ALWAYS runs
# ----------------------------
def run_maskcut_always(args, stem, out_dir, img_upright_pil, vitfeat_model):
    from maskcut import maskcut as maskcut_fn

    bipartitions, eigvecs, I_new = maskcut_fn(
        img_upright_pil,
        vitfeat_model,
        args.patch_size,
        args.tau,
        N=args.maskcut_iters,
        fixed_size=args.fixed_size,
        cpu=args.cpu
    )

    I_new_np = np.array(I_new, dtype=np.uint8)

    for i, bip in enumerate(bipartitions, start=1):
        bip01 = normalize01(bip)
        mask_bin = (bip01 > 0.5).astype(np.float32)

        save_svg_img(mask_bin, os.path.join(out_dir, f"{stem}_maskcut_pred_mask_iter{i}.svg"),
                     cmap="gray", title=f"MaskCut bipartition (iter {i})", vmin=0, vmax=1)

        overlay = overlay_binary_mask(I_new_np, mask_bin, alpha=args.alpha, color=(0, 255, 0))
        save_svg_img(overlay, os.path.join(out_dir, f"{stem}_maskcut_pred_overlay_iter{i}.svg"),
                     title=f"MaskCut overlay (iter {i})")

        if eigvecs is not None and len(eigvecs) >= i:
            eig = eigvecs[i - 1]
            save_svg_img(eig, os.path.join(out_dir, f"{stem}_maskcut_eigvec_iter{i}.svg"),
                         cmap="viridis", title=f"MaskCut eigenvector upsampled (iter {i})")


# ----------------------------
# Main
# ----------------------------
def main():
    ap = argparse.ArgumentParser("inference_viz.py (SVG-only): ViT focus + MaskCut diagnostics + MaskCut outputs")
    ap.add_argument("--img-path", required=True, type=str)
    ap.add_argument("--out-dir", required=True, type=str)
    ap.add_argument("--save-name", default=None, type=str)

    ap.add_argument("--vit-arch", default="base", choices=["base", "small"])
    ap.add_argument("--vit-feat", default="k", choices=["k", "q", "v", "kqv"])
    ap.add_argument("--patch-size", default=8, type=int, choices=[8, 16])
    ap.add_argument("--pretrain-path", default=None, type=str)

    ap.add_argument("--fixed-size", default=480, type=int)
    ap.add_argument("--alpha", default=0.55, type=float)
    ap.add_argument("--tau", default=0.15, type=float)

    ap.add_argument("--affinity-heatmap-max", default=512, type=int)

    # THIS is your control knob (default 1)
    ap.add_argument("--maskcut-iters", default=1, type=int,
                    help="Number of recursive MaskCut iterations (segments). Default 1.")

    ap.add_argument("--cpu", action="store_true")
    args = ap.parse_args()

    os.makedirs(args.out_dir, exist_ok=True)

    if args.pretrain_path is None:
        args.pretrain_path = default_dino_url(args.vit_arch, args.patch_size)

    I_upright = load_rgb_upright(args.img_path).convert("RGB")
    stem = args.save_name if args.save_name else os.path.splitext(os.path.basename(args.img_path))[0]

    # Save original native upright
    save_svg_img(np.array(I_upright, dtype=np.uint8),
                 os.path.join(args.out_dir, f"{stem}_orig_native.svg"))

    # Fixed-size for consistent patch grid
    I = I_upright.resize((args.fixed_size, args.fixed_size), Image.LANCZOS)
    I_np = np.array(I, dtype=np.uint8)
    save_svg_img(I_np, os.path.join(args.out_dir, f"{stem}_orig.svg"))

    bb = load_vitfeat(args.vit_arch, args.vit_feat, args.patch_size, args.pretrain_path, cpu=args.cpu)

    x = ToTensor(I).unsqueeze(0)
    if (not args.cpu) and torch.cuda.is_available():
        x = x.cuda()

    with torch.no_grad():
        feats = bb(x)[0]  # (C, N)

    H = W = args.fixed_size
    h_p, w_p = H // args.patch_size, W // args.patch_size
    N_expected = h_p * w_p
    if feats.shape[-1] != N_expected:
        raise RuntimeError(f"Patch mismatch: feats N={feats.shape[-1]} vs expected {N_expected}.")

    dims_hw = (h_p, w_p)

    # (A) Attention focus
    attn_patch = get_cls_attention_map(bb, x, args.patch_size)
    save_svg_img(attn_patch, os.path.join(args.out_dir, f"{stem}_attn_cls2patch_patch.svg"),
                 cmap="viridis", title="CLS→patch attention (mean heads)", vmin=0, vmax=1)

    attn_big = np.array(
        Image.fromarray((attn_patch * 255).astype(np.uint8)).resize((W, H), Image.BILINEAR),
        dtype=np.uint8
    ).astype(np.float32) / 255.0
    save_svg_img(attn_big, os.path.join(args.out_dir, f"{stem}_attn_cls2patch_up.svg"),
                 cmap="viridis", title="CLS→patch attention (upsampled)", vmin=0, vmax=1)

    save_svg_img(overlay_heat_on_rgb(I_np, attn_big, alpha=args.alpha),
                 os.path.join(args.out_dir, f"{stem}_attn_overlay.svg"),
                 title="Attention overlay")

    # (B) Feature energy
    feat_energy = torch.norm(feats, p=2, dim=0).detach().cpu().numpy().reshape(dims_hw)
    feat_energy01 = normalize01(feat_energy)
    save_svg_img(feat_energy01, os.path.join(args.out_dir, f"{stem}_feat_energy_patch.svg"),
                 cmap="viridis", title="ViT feature energy (L2) per patch", vmin=0, vmax=1)

    feat_energy_big = np.array(
        Image.fromarray((feat_energy01 * 255).astype(np.uint8)).resize((W, H), Image.BILINEAR),
        dtype=np.uint8
    ).astype(np.float32) / 255.0
    save_svg_img(overlay_heat_on_rgb(I_np, feat_energy_big, alpha=args.alpha),
                 os.path.join(args.out_dir, f"{stem}_feat_energy_overlay.svg"),
                 title="Feature energy overlay")

    # (C) Affinity + eigenvector
    A, D = get_affinity_matrix(feats, args.tau)
    save_svg_hist(A.ravel(), os.path.join(args.out_dir, f"{stem}_affinity_hist.svg"),
                  bins=80, title="Affinity histogram (thresholded)", log_y=True)

    if A.shape[0] <= args.affinity_heatmap_max:
        save_svg_img(A.astype(np.float32), os.path.join(args.out_dir, f"{stem}_affinity_heatmap.svg"),
                     cmap="viridis", title="Affinity heatmap")

    v2 = second_smallest_eigenvector(A, D)
    eig_raw = v2.reshape(dims_hw)
    save_svg_img(eig_raw, os.path.join(args.out_dir, f"{stem}_eigvec_raw.svg"),
                 cmap="viridis", title="Second-smallest eigenvector (raw)")

    eig_big = np.array(
        Image.fromarray((normalize01(eig_raw) * 255).astype(np.uint8)).resize((W, H), Image.BILINEAR),
        dtype=np.uint8
    ).astype(np.float32) / 255.0
    abs_eig = normalize01(np.abs((eig_big * 2.0) - 1.0))
    save_svg_img(overlay_heat_on_rgb(I_np, abs_eig, alpha=args.alpha),
                 os.path.join(args.out_dir, f"{stem}_focus_abs_eig_overlay.svg"),
                 title="|Eigenvector| overlay")

    # (D) PCA + overlay
    feats_np = feats.detach().cpu().numpy().T  # (N, C)
    pca3 = pca_numpy(feats_np, k=3)            # (N, 3)
    pca_rgb_u8 = (pca_to_rgb01(pca3, dims_hw) * 255).astype(np.uint8)
    save_svg_img(pca_rgb_u8, os.path.join(args.out_dir, f"{stem}_pca_rgb_patch.svg"),
                 title="PCA RGB on patch grid")

    pca_big = np.array(Image.fromarray(pca_rgb_u8).resize((W, H), Image.BILINEAR), dtype=np.uint8)
    pca_overlay = ((1 - args.alpha) * I_np.astype(np.float32) + args.alpha * pca_big.astype(np.float32)).astype(np.uint8)
    save_svg_img(pca_overlay, os.path.join(args.out_dir, f"{stem}_pca_overlay.svg"),
                 title="PCA overlay")

    # (E) MaskCut ALWAYS runs (default iters=1)
    run_maskcut_always(args, stem, args.out_dir, I_upright, bb)

    print("\n[done] MaskCut ran with maskcut-iters =", args.maskcut_iters)
    print("[done] SVGs saved in:", args.out_dir)


if __name__ == "__main__":
    main()
