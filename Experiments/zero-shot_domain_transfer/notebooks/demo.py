#!/usr/bin/env python3
# demo.py (UPDATED: orig.svg + pred_mask.svg + pred_overlay.svg + gt_mask.svg, EXIF-safe)

import os
import argparse
import numpy as np
from pathlib import Path

from PIL import Image
import torch
from scipy import ndimage

from pycocotools.coco import COCO
import pycocotools.mask as maskUtils  # robust decode

import matplotlib.pyplot as plt  # SVG saving

import dino
from crf import densecrf
from maskcut import maskcut
from third_party.TokenCut.unsupervised_saliency_detection import metric

from utils_exif import load_rgb_upright  # EXIF-upright loader


# -------------------------
# SVG save helper
# -------------------------
def save_svg_img(array, out_path, is_mask=False):
    """
    Save RGB (HxWx3 uint8) or mask (HxW uint8) to SVG using matplotlib.
    """
    plt.figure(figsize=(6, 6))
    plt.axis("off")
    if is_mask:
        plt.imshow(array, cmap="gray", vmin=0, vmax=255)
    else:
        plt.imshow(array)
    plt.savefig(out_path, format="svg", bbox_inches="tight", pad_inches=0)
    plt.close()


# -------------------------
# Overlay helper
# -------------------------
def overlay_mask_rgb(image_rgb_u8, mask_u8, alpha=0.6, color=(0, 255, 0)):
    """
    image_rgb_u8: HxWx3 uint8
    mask_u8: HxW uint8, values 0 or 255 (or any thresholdable)
    """
    out = image_rgb_u8.copy()
    m = mask_u8 > 127
    if not np.any(m):
        return out
    col = np.array(color, dtype=np.float32)
    out[m] = (out[m].astype(np.float32) * (1 - alpha) + col * alpha).astype(np.uint8)
    return out


# -------------------------
# Robust GT decode (handles Invalid RLE)
# -------------------------
def safe_ann_to_mask(coco, ann, H, W):
    """
    Robustly convert a COCO annotation to a binary mask.
    Handles:
      - polygon segmentations (list)
      - uncompressed RLE (counts list)
      - compressed RLE (counts string/bytes)
    Returns:
      mask_bool (H,W) or None if it can't be decoded.
    """
    try:
        m = coco.annToMask(ann)
        if m is None:
            return None
        return m.astype(bool)
    except Exception:
        pass

    seg = ann.get("segmentation", None)
    if seg is None:
        return None

    if isinstance(seg, list):
        try:
            rles = maskUtils.frPyObjects(seg, H, W)
            rle = maskUtils.merge(rles)
            m = maskUtils.decode(rle)
            if m.ndim == 3:
                m = m[:, :, 0]
            return m.astype(bool)
        except Exception:
            return None

    if isinstance(seg, dict):
        rle = seg.copy()
        try:
            if "size" not in rle or not rle["size"]:
                rle["size"] = [H, W]
            if isinstance(rle.get("counts", None), list):
                rle = maskUtils.frPyObjects(rle, H, W)
            m = maskUtils.decode(rle)
            if m.ndim == 3:
                m = m[:, :, 0]
            return m.astype(bool)
        except Exception:
            return None

    return None


# -------------------------
# Backbone loader
# -------------------------
def load_backbone(vit_arch, vit_feat, patch_size, pretrain_path, cpu=False):
    feat_dim = 768 if vit_arch == "base" else 384

    if pretrain_path is not None:
        url = pretrain_path
    else:
        if vit_arch == "base" and patch_size == 8:
            url = "https://dl.fbaipublicfiles.com/dino/dino_vitbase8_pretrain/dino_vitbase8_pretrain.pth"
        elif vit_arch == "small" and patch_size == 8:
            url = "https://dl.fbaipublicfiles.com/dino/dino_deitsmall8_300ep_pretrain/dino_deitsmall8_300ep_pretrain.pth"
        elif vit_arch == "base" and patch_size == 16:
            url = "https://dl.fbaipublicfiles.com/dino/dino_vitbase16_pretrain/dino_vitbase16_pretrain.pth"
        elif vit_arch == "small" and patch_size == 16:
            url = "https://dl.fbaipublicfiles.com/dino/dino_deitsmall16_300ep_pretrain/dino_deitsmall16_300ep_pretrain.pth"
        else:
            raise ValueError(f"Unsupported vit_arch={vit_arch}, patch_size={patch_size}")

    bb = dino.ViTFeat(url, feat_dim, vit_arch, vit_feat, patch_size)
    bb.eval()
    if (not cpu) and torch.cuda.is_available():
        bb.cuda()
    return bb


def main():
    ap = argparse.ArgumentParser("MaskCut single-image: orig + pred mask + pred overlay + GT mask (SVG, EXIF-safe)")
    ap.add_argument("--img-path", required=True, type=str)
    ap.add_argument("--gt-json", required=True, type=str)
    ap.add_argument("--out-dir", required=True, type=str)

    ap.add_argument("--save-name", default=None, type=str,
                    help="Base name for saved files (no extension). Default: image stem.")
    ap.add_argument("--pred-index", default=1, type=int,
                    help="Which predicted mask to save (1-based). Default 1.")
    ap.add_argument("--gt-index", default=1, type=int,
                    help="Which GT mask to save (1-based, after filtering valid decodes). Default 1.")

    # overlay look
    ap.add_argument("--overlay-alpha", default=0.6, type=float)
    ap.add_argument("--overlay-color", default="0,255,0", type=str,
                    help="Overlay color as 'R,G,B' (0-255). Default green.")

    # ViT/MaskCut
    ap.add_argument("--vit-arch", default="base", choices=["base", "small"])
    ap.add_argument("--vit-feat", default="k", choices=["k", "q", "v", "kqv"])
    ap.add_argument("--patch-size", default=8, type=int, choices=[8, 16])
    ap.add_argument("--pretrain_path", default=None, type=str)

    ap.add_argument("--fixed_size", default=480, type=int)
    ap.add_argument("--N", default=1, type=int)
    ap.add_argument("--tau", default=0.15, type=float)
    ap.add_argument("--cpu", action="store_true")

    args = ap.parse_args()
    os.makedirs(args.out_dir, exist_ok=True)

    img_path = args.img_path
    stem = args.save_name if args.save_name else Path(img_path).stem

    # parse color
    try:
        r, g, b = [int(x) for x in args.overlay_color.split(",")]
        overlay_color = (r, g, b)
    except Exception:
        overlay_color = (0, 255, 0)

    # EXIF-upright load
    I_upright = load_rgb_upright(img_path)
    W, H = I_upright.size
    I_np = np.array(I_upright, dtype=np.uint8)

    # save original
    save_svg_img(I_np, os.path.join(args.out_dir, f"{stem}_orig.svg"), is_mask=False)

    # backbone
    backbone = load_backbone(args.vit_arch, args.vit_feat, args.patch_size, args.pretrain_path, cpu=args.cpu)

    # MaskCut on upright PIL
    bipartitions, _, I_new = maskcut(
        I_upright, backbone, args.patch_size, args.tau,
        N=args.N, fixed_size=args.fixed_size, cpu=args.cpu
    )

    # predicted masks
    pred_masks = []
    for bip in bipartitions:
        pm_prob = densecrf(np.array(I_new), bip)
        pm_bin = ndimage.binary_fill_holes(pm_prob >= 0.5)

        m1 = torch.from_numpy(bip)
        m2 = torch.from_numpy(pm_bin.astype(np.float32))
        if (not args.cpu) and torch.cuda.is_available():
            m1 = m1.cuda()
            m2 = m2.cuda()

        if metric.IoU(m1, m2) < 0.5:
            continue

        pm_u8 = (pm_bin.astype(np.uint8) * 255)
        pm_resized_u8 = np.array(Image.fromarray(pm_u8).resize((W, H), Image.NEAREST), dtype=np.uint8)
        pred_masks.append(pm_resized_u8)

    if len(pred_masks) == 0:
        print("[warn] No valid predicted masks after CRF consistency filter. Saved only original.")
    else:
        pidx = max(1, min(args.pred_index, len(pred_masks))) - 1
        pred_u8 = pred_masks[pidx]

        save_svg_img(pred_u8, os.path.join(args.out_dir, f"{stem}_pred_mask.svg"), is_mask=True)

        pred_overlay = overlay_mask_rgb(I_np, pred_u8, alpha=args.overlay_alpha, color=overlay_color)
        save_svg_img(pred_overlay, os.path.join(args.out_dir, f"{stem}_pred_overlay.svg"), is_mask=False)

    # ---- GT mask ----
    coco_gt = COCO(args.gt_json)
    base = os.path.basename(img_path).lower()

    gt_img_id = None
    for iid in coco_gt.getImgIds():
        rec = coco_gt.loadImgs(iid)[0]
        fn = rec.get("file_name", "")
        if os.path.basename(fn).lower() == base:
            gt_img_id = iid
            break

    if gt_img_id is None:
        print(f"[warn] file_name '{os.path.basename(img_path)}' not found in GT json. Saved orig/pred only.")
        return

    gt_ann_ids = coco_gt.getAnnIds(imgIds=[gt_img_id])
    gt_anns = coco_gt.loadAnns(gt_ann_ids)

    gt_masks = []
    for ann in gt_anns:
        gt_bool = safe_ann_to_mask(coco_gt, ann, H, W)
        if gt_bool is None:
            continue
        gt_u8 = (gt_bool.astype(np.uint8) * 255)
        if gt_u8.shape != (H, W):
            gt_u8 = np.array(Image.fromarray(gt_u8).resize((W, H), Image.NEAREST), dtype=np.uint8)
        if gt_u8.sum() > 0:
            gt_masks.append(gt_u8)

    if len(gt_masks) == 0:
        print("[warn] GT exists but no valid masks found/decoded for this image. Saved orig/pred only.")
        return

    gidx = max(1, min(args.gt_index, len(gt_masks))) - 1
    save_svg_img(gt_masks[gidx], os.path.join(args.out_dir, f"{stem}_gt_mask.svg"), is_mask=True)

    print(f"[done] Saved:\n  {stem}_orig.svg\n  {stem}_pred_mask.svg\n  {stem}_pred_overlay.svg\n  {stem}_gt_mask.svg")


if __name__ == "__main__":
    main()
