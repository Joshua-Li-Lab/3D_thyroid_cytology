"""
03_cell_segmentation_3d.py
==========================
3D Cellpose segmentation of stacked cluster crops + Z-axis correction, then
export the per-cell 2D/3D view set used by the CNN stage.

Phase 1: preliminary Cellpose 3D on a sample of NORMAL crops (anisotropy=1.0)
         to measure XY/ZY/ZX diameters.
Phase 2: compute Z correction (z_zoom_factor = 1/s) from the Normal ratios.
Phase 3: re-segment ALL crops, export per-cell corrected RGB views.

INPUT  : <SEG_INPUT_ROOT>/<label>/<slide>/<cluster>.tif   (stage 02 output; 4D Z,Y,X,3)
OUTPUT : <PER_CELL_ROOT>/<label>/<slide>/<cluster>/cell_XXXXX/rgb_raw/*.tif

The exported file names match exactly what stage 04 loads.

Requirements: numpy, pandas, cellpose, tifffile, scipy, scikit-image, tqdm
"""

import os
import gc
import glob
import json
import time

import numpy as np
import pandas as pd
from cellpose import models
from tifffile import TiffFile, imsave
from scipy.ndimage import binary_fill_holes, zoom
from skimage.morphology import remove_small_holes, closing, opening, disk
from skimage.filters import gaussian
from tqdm import tqdm

# ============================= USER CONFIG =============================
SEG_INPUT_ROOT = "path/to/stacked_crops"      # stage 02 output (has tumor/ and normal/)
PER_CELL_ROOT = "path/to/per_cell_images"     # stage 03 output (feeds stage 04)
WHOLE_CORRECTED_ROOT = "path/to/whole_corrected"
Z_INFO_DIR = "path/to/z_correction"

LABELS = ("normal", "tumor")
VARIANT_FOLDER = "rgb_raw"                     # MUST match stage 04 VARIANT_FOLDER

PADDING = 0                                    # padding for measurement crops
EXPORT_PADDING = 5                             # padding (voxels) for exported crops

NORMAL_PARAMS = {"diam": 80,  "flow_th": 0.1, "cellprob_th": 0.9, "min_sz": 2700, "max_sz": 12000}
TUMOR_PARAMS  = {"diam": 120, "flow_th": 0.1, "cellprob_th": 0.9, "min_sz": 3950, "max_sz": 12000}

MIN_XY_DIAMETER = 5.0
RATIO_BOUNDS = (0.05, 20.0)
TRIM_PERCENTILES = (2.0, 98.0)
AGG_METHOD = "median"

APPLY_ANISOTROPY_TO_CELLPOSE = False
SAVE_WHOLE_IMAGE_CORRECTED = True
PHASE1_NORMAL_SAMPLE = 10                       # number of normal crops for Z estimation (None = all)

RUN_PHASE_1 = True
RUN_PHASE_2 = True
RUN_PHASE_3 = True
Z_CORRECTION_OVERRIDE = None
USE_GPU = True
# ======================================================================


def clamp(val, vmin, vmax):
    return max(vmin, min(vmax, val))


def plane_diameter(mask2d):
    """Approximate 2D-plane diameter as the bounding-box diagonal (px)."""
    ys, xs = np.where(mask2d)
    if ys.size == 0:
        return 0.0
    dy = ys.max() - ys.min() + 1
    dx = xs.max() - xs.min() + 1
    return float(np.sqrt(dy ** 2 + dx ** 2))


def export_views(volume, mid_z, mid_y, mid_x, out_folder, dtype):
    """Export the exact view set consumed by stage 04."""
    os.makedirs(out_folder, exist_ok=True)
    Zc, Yc, Xc = volume.shape[0], volume.shape[1], volume.shape[2]
    mid_z = clamp(mid_z, 0, Zc - 1)
    mid_y = clamp(mid_y, 0, Yc - 1)
    mid_x = clamp(mid_x, 0, Xc - 1)

    # central XY plane
    imsave(os.path.join(out_folder, "1_middle_layer.tif"), volume[mid_z].astype(dtype))
    # three adjacent XY planes
    z_idx = [clamp(mid_z + o, 0, Zc - 1) for o in (-1, 0, 1)]
    imsave(os.path.join(out_folder, "2_xy_spaced_1.tif"), volume[z_idx].astype(dtype))
    # tri-planar orthogonal views
    imsave(os.path.join(out_folder, "3_triplanar_xy.tif"), volume[mid_z].astype(dtype))
    if volume.ndim == 4:
        zy = volume[:, :, mid_x, :]
        zx = volume[:, mid_y, :, :]
    else:
        zy = volume[:, :, mid_x]
        zx = volume[:, mid_y, :]
    imsave(os.path.join(out_folder, "3_triplanar_zy.tif"), zy.astype(dtype))
    imsave(os.path.join(out_folder, "3_triplanar_zx.tif"), zx.astype(dtype))


def list_crops(root, labels):
    """Return list of dicts: {path,label,slide,cluster}."""
    out = []
    for label in labels:
        base = os.path.join(root, label)
        if not os.path.isdir(base):
            continue
        for slide in sorted(os.listdir(base)):
            sdir = os.path.join(base, slide)
            if not os.path.isdir(sdir):
                continue
            for f in sorted(glob.glob(os.path.join(sdir, "*.tif"))):
                out.append(dict(path=f, label=label, slide=slide,
                                cluster=os.path.splitext(os.path.basename(f))[0]))
    return out


# --------------------------- PHASE 1 / 3 core ---------------------------
def segment_file(input_file, model, file_type, anisotropy, records):
    """Run 3D Cellpose on one crop, append diameter records, return (img, masks)."""
    print("\n" + "=" * 80)
    print(f"Segmenting: {input_file}  (anisotropy={anisotropy:.4f})")
    t_start = time.time()

    with TiffFile(input_file) as tif:
        img = np.array([page.asarray() for page in tif.pages])
    print(f"  Loaded shape {img.shape}, dtype {img.dtype}")

    if img.ndim != 4 or img.shape[-1] != 3:
        print("  Skipping: not a 4D RGB stack (Z, Y, X, 3).")
        return None, None

    z_img, y_img, x_img, _ = img.shape
    params = TUMOR_PARAMS if file_type == "tumor" else NORMAL_PARAMS

    masks, flows, styles = model.eval(
        img, diameter=params["diam"], channels=[0, 0], do_3D=True,
        channel_axis=-1, z_axis=0, flow_threshold=params["flow_th"],
        cellprob_threshold=params["cellprob_th"], min_size=params["min_sz"],
        resample=False, anisotropy=anisotropy,
    )
    del flows, styles
    gc.collect()

    # Relabel contiguously
    unique_labels = np.unique(masks)
    label_map = {old: new for new, old in enumerate(unique_labels[1:], start=1)}
    relabeled = np.zeros_like(masks, dtype=np.uint16)
    for old, new in label_map.items():
        relabeled[masks == old] = new
    masks = relabeled

    # Fill holes + smooth
    for cell_id in tqdm(np.unique(masks)[1:], desc="    Smoothing", leave=False):
        bm = (masks == cell_id).astype(np.uint8)
        bm = binary_fill_holes(bm).astype(np.uint8)
        for z in range(bm.shape[0]):
            s = bm[z].astype(bool)
            s = remove_small_holes(s, area_threshold=200)
            s = closing(s, disk(3))
            s = opening(s, disk(2))
            s = gaussian(s.astype(float), sigma=1.5) > 0.5
            bm[z] = s.astype(np.uint8)
        masks[masks == cell_id] = 0
        masks[bm > 0] = cell_id

    # Remove oversized cells
    unique, counts = np.unique(masks, return_counts=True)
    for lab in unique[1:][counts[1:] > params["max_sz"]]:
        masks[masks == lab] = 0

    # Upsample masks to full image resolution
    sf = (z_img / masks.shape[0], y_img / masks.shape[1], x_img / masks.shape[2])
    masks = zoom(masks, zoom=sf, order=0).astype(np.uint16)

    # Diameter records (for Z-correction)
    pad = PADDING
    for cell_id in [l for l in np.unique(masks) if l != 0]:
        coords = np.argwhere(masks == cell_id)
        if coords.size == 0:
            continue
        z_min, y_min, x_min = coords.min(axis=0)
        z_max, y_max, x_max = coords.max(axis=0)
        if (z_min == 0 or y_min == 0 or x_min == 0 or
                z_max == z_img - 1 or y_max == y_img - 1 or x_max == x_img - 1):
            continue
        mid_z = (z_min + z_max) // 2
        mid_y = (y_min + y_max) // 2
        mid_x = (x_min + x_max) // 2
        z0 = clamp(z_min - pad, 0, z_img - 1); z1 = clamp(z_max + pad, 0, z_img - 1)
        y0 = clamp(y_min - pad, 0, y_img - 1); y1 = clamp(y_max + pad, 0, y_img - 1)
        x0 = clamp(x_min - pad, 0, x_img - 1); x1 = clamp(x_max + pad, 0, x_img - 1)
        cell_mask = (masks[z0:z1 + 1, y0:y1 + 1, x0:x1 + 1] == cell_id)
        rel_z, rel_y, rel_x = mid_z - z0, mid_y - y0, mid_x - x0
        records.append({
            "file": os.path.basename(input_file), "file_type": file_type,
            "cell_id": int(cell_id),
            "diameter_xy_px": round(plane_diameter(cell_mask[rel_z]), 2),
            "diameter_zy_px": round(plane_diameter(cell_mask[:, :, rel_x]), 2),
            "diameter_zx_px": round(plane_diameter(cell_mask[:, rel_y, :]), 2),
        })

    print(f"  Done in {time.time() - t_start:.1f}s")
    return img, masks


# --------------------------- PHASE 2: Z correction ---------------------------
def compute_z_correction(normal_records, z_info_dir):
    os.makedirs(z_info_dir, exist_ok=True)
    if not normal_records:
        print("\nWARNING: no normal records. Z correction = 1.0")
        return 1.0

    df = pd.DataFrame(normal_records)
    df = df[df["diameter_xy_px"] >= MIN_XY_DIAMETER].copy()
    if df.empty:
        print("\nWARNING: no valid normal cells. Z correction = 1.0")
        return 1.0

    df["ratio_zy"] = df["diameter_zy_px"] / df["diameter_xy_px"]
    df["ratio_zx"] = df["diameter_zx_px"] / df["diameter_xy_px"]

    rmin, rmax = RATIO_BOUNDS
    df = df[df["ratio_zy"].between(rmin, rmax) & df["ratio_zx"].between(rmin, rmax)].copy()

    if TRIM_PERCENTILES is not None and not df.empty:
        p_lo, p_hi = TRIM_PERCENTILES
        for col in ("ratio_zy", "ratio_zx"):
            vals = df[col].dropna().astype(float)
            if vals.empty:
                continue
            lo, hi = np.percentile(vals, [p_lo, p_hi])
            df = df[df[col].between(lo, hi)]

    if df.empty:
        print("\nWARNING: no cells after filtering. Z correction = 1.0")
        return 1.0

    if AGG_METHOD == "median":
        r_zy = float(np.median(df["ratio_zy"]))
        r_zx = float(np.median(df["ratio_zx"]))
    else:
        r_zy = float(np.mean(df["ratio_zy"]))
        r_zx = float(np.mean(df["ratio_zx"]))

    avg_ratio = (r_zy + r_zx) / 2.0
    val = 2.0 * avg_ratio ** 2 - 1.0
    if val <= 0:
        print(f"\nWARNING: avg_ratio={avg_ratio:.4f} too small. Z correction = 1.0")
        return 1.0

    s = float(np.sqrt(val))
    z_zoom_factor = 1.0 / s

    summary = {
        "n_cells_used": int(len(df)), "agg_method": AGG_METHOD,
        "ratio_zy_over_xy": r_zy, "ratio_zx_over_xy": r_zx, "avg_ratio": avg_ratio,
        "z_stretch_factor_s": s, "z_zoom_factor": z_zoom_factor,
        "cellpose_anisotropy_s": s,
        "apply_anisotropy_to_cellpose": APPLY_ANISOTROPY_TO_CELLPOSE,
    }
    with open(os.path.join(z_info_dir, "z_correction_info.json"), "w") as f:
        json.dump(summary, f, indent=2)
    df.to_csv(os.path.join(z_info_dir, "normal_cells_for_z_correction.csv"), index=False)

    print(f"\n{'=' * 60}\nZ-AXIS CORRECTION")
    print(f"  cells used            : {len(df)}")
    print(f"  {AGG_METHOD} ratio_zy : {r_zy:.4f}")
    print(f"  {AGG_METHOD} ratio_zx : {r_zx:.4f}")
    print(f"  z stretch factor s    : {s:.4f}")
    print(f"  z zoom factor (1/s)   : {z_zoom_factor:.4f}")
    return z_zoom_factor


# --------------------------- PHASE 3: export ---------------------------
def export_file_cells(img, masks, z_zoom_factor, label, slide, cluster):
    z_img, y_img, x_img, _ = img.shape
    need_correction = abs(z_zoom_factor - 1.0) > 1e-6

    if SAVE_WHOLE_IMAGE_CORRECTED:
        whole_dir = os.path.join(WHOLE_CORRECTED_ROOT, label, slide)
        os.makedirs(whole_dir, exist_ok=True)
        if need_correction:
            whole = zoom(img.astype(np.float32), [z_zoom_factor, 1, 1, 1], order=1)
            whole = np.clip(whole, 0, 255).astype(img.dtype)
        else:
            whole = img
        imsave(os.path.join(whole_dir, f"{cluster}_3D_rgb_corrected.tif"), whole)
        if need_correction:
            del whole; gc.collect()

    cell_root = os.path.join(PER_CELL_ROOT, label, slide, cluster)
    epad = EXPORT_PADDING
    for cell_id in tqdm([l for l in np.unique(masks) if l != 0],
                        desc=f"    export {cluster}", leave=False):
        coords = np.argwhere(masks == cell_id)
        if coords.size == 0:
            continue
        z_min, y_min, x_min = coords.min(axis=0)
        z_max, y_max, x_max = coords.max(axis=0)
        if (z_min == 0 or y_min == 0 or x_min == 0 or
                z_max == z_img - 1 or y_max == y_img - 1 or x_max == x_img - 1):
            continue
        mid_z = (z_min + z_max) // 2
        mid_y = (y_min + y_max) // 2
        mid_x = (x_min + x_max) // 2
        z0 = clamp(z_min - epad, 0, z_img - 1); z1 = clamp(z_max + epad, 0, z_img - 1)
        y0 = clamp(y_min - epad, 0, y_img - 1); y1 = clamp(y_max + epad, 0, y_img - 1)
        x0 = clamp(x_min - epad, 0, x_img - 1); x1 = clamp(x_max + epad, 0, x_img - 1)

        cell_rgb = img[z0:z1 + 1, y0:y1 + 1, x0:x1 + 1, :]
        rel_z, rel_y, rel_x = mid_z - z0, mid_y - y0, mid_x - x0

        if need_correction:
            cell_corr = zoom(cell_rgb.astype(np.float32), [z_zoom_factor, 1, 1, 1], order=1)
            cell_corr = np.clip(cell_corr, 0, 255).astype(img.dtype)
            rel_z_corr = clamp(int(round(rel_z * z_zoom_factor)), 0, cell_corr.shape[0] - 1)
        else:
            cell_corr, rel_z_corr = cell_rgb, rel_z

        out = os.path.join(cell_root, f"cell_{cell_id:05d}", VARIANT_FOLDER)
        export_views(cell_corr, rel_z_corr, rel_y, rel_x, out, img.dtype)


def main():
    for d in (PER_CELL_ROOT, WHOLE_CORRECTED_ROOT, Z_INFO_DIR):
        os.makedirs(d, exist_ok=True)

    all_crops = list_crops(SEG_INPUT_ROOT, LABELS)
    normal_crops = [c for c in all_crops if c["label"] == "normal"]
    print(f"Found {len(all_crops)} crops ({len(normal_crops)} normal).")

    model = models.CellposeModel(gpu=USE_GPU, model_type="cyto3") \
        if (RUN_PHASE_1 or RUN_PHASE_3) else None

    # ---------------- PHASE 1 ----------------
    normal_records = []
    if RUN_PHASE_1 and normal_crops:
        if PHASE1_NORMAL_SAMPLE is not None and PHASE1_NORMAL_SAMPLE < len(normal_crops):
            idx = np.linspace(0, len(normal_crops) - 1, PHASE1_NORMAL_SAMPLE, dtype=int)
            phase1 = [normal_crops[i] for i in idx]
        else:
            phase1 = normal_crops
        print(f"\n# PHASE 1: {len(phase1)} normal crops (anisotropy=1.0)")
        for c in tqdm(phase1, desc="Phase 1"):
            img, masks = segment_file(c["path"], model, "normal", 1.0, normal_records)
            del img, masks; gc.collect()

    # ---------------- PHASE 2 ----------------
    if Z_CORRECTION_OVERRIDE is not None:
        z_zoom_factor = float(Z_CORRECTION_OVERRIDE)
    elif RUN_PHASE_2:
        print("\n# PHASE 2: Z-axis correction")
        z_zoom_factor = compute_z_correction(normal_records, Z_INFO_DIR)
    else:
        jp = os.path.join(Z_INFO_DIR, "z_correction_info.json")
        z_zoom_factor = float(json.load(open(jp)).get("z_zoom_factor", 1.0)) \
            if os.path.exists(jp) else 1.0

    cellpose_anisotropy = 1.0 / z_zoom_factor if z_zoom_factor > 0 else 1.0
    seg_anisotropy = cellpose_anisotropy if APPLY_ANISOTROPY_TO_CELLPOSE else 1.0
    print(f"\n  z_zoom_factor={z_zoom_factor:.4f}  seg_anisotropy={seg_anisotropy:.4f}")

    # ---------------- PHASE 3 ----------------
    if RUN_PHASE_3:
        print(f"\n# PHASE 3: segment + export ({len(all_crops)} crops)")
        for c in tqdm(all_crops, desc="Phase 3"):
            recs = []
            img, masks = segment_file(c["path"], model, c["label"], seg_anisotropy, recs)
            if masks is not None:
                export_file_cells(img, masks, z_zoom_factor,
                                  c["label"], c["slide"], c["cluster"])
            del img, masks; gc.collect()

    print("\nAll done.")


if __name__ == "__main__":
    main()