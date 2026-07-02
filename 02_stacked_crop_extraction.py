"""
02_stacked_crop_extraction.py
=============================
For every cluster crop listed in stage 01's manifests, read the SAME region
from every pyramid page of the source slide and write one multi-page
(Z-stacked) RGB TIFF, organised by class label and slide.

INPUT  : <MANIFEST_ROOT>/<label>/<slide>/crop_manifest.csv   (from stage 01)
OUTPUT : <STACKED_ROOT>/<label>/<slide>/<cluster_id>.tif

Requirements: numpy, pandas, tifffile, tqdm
"""

import os
import glob

import numpy as np
import pandas as pd
from tifffile import TiffFile, imwrite
from tqdm import tqdm

# ============================= USER CONFIG =============================
MANIFEST_ROOT = "path/to/01_cluster_crops"     # stage 01 output
STACKED_ROOT = "path/to/stacked_crops"         # stage 02 output
FULL_PAGE_PIXEL_LIMIT = 80_000_000             # read whole page below this size
# ======================================================================


def extract_crop_strips(tif, layer_index, x_offset, y_offset, width, height):
    """Strip-based crop extraction for large pages (reads only needed strips)."""
    page = tif.pages[layer_index]
    jpegtables = None
    if 347 in page.tags:
        jpegtables = page.tags[347].value
    elif 347 in tif.pages[0].tags:
        jpegtables = tif.pages[0].tags[347].value

    iw, il = page.imagewidth, page.imagelength
    spp, dtype, rps = page.samplesperpixel, page.dtype, page.rowsperstrip
    offsets, bytecounts = page.dataoffsets, page.databytecounts

    if x_offset + width > iw or y_offset + height > il:
        raise ValueError(f"Crop exceeds bounds ({x_offset}+{width} vs {iw}, "
                         f"{y_offset}+{height} vs {il})")

    crop = np.zeros((height, width, spp), dtype=dtype)
    fh = tif.filehandle
    first_strip = y_offset // rps
    last_strip = min((y_offset + height - 1) // rps, len(offsets) - 1)

    row_cursor = 0
    for si in range(first_strip, last_strip + 1):
        sr_start = si * rps
        sr_end = min(sr_start + rps, il)
        fh.seek(offsets[si])
        raw = fh.read(bytecounts[si])
        decoded = page.decode(raw, si, jpegtables=jpegtables)[0]
        decoded = decoded.reshape((sr_end - sr_start, iw, spp))
        ov_start = max(sr_start, y_offset)
        ov_end = min(sr_end, y_offset + height)
        ov_h = ov_end - ov_start
        rs = ov_start - sr_start
        crop[row_cursor:row_cursor + ov_h] = decoded[rs:rs + ov_h, x_offset:x_offset + width]
        row_cursor += ov_h

    if crop.shape[-1] == 1:
        crop = np.repeat(crop, 3, axis=-1)
    return crop


def stack_one_slide(manifest_csv, label_name, slide_name):
    df = pd.read_csv(manifest_csv)
    if df.empty:
        return
    raw_path = df["raw_path"].iloc[0]
    if not os.path.exists(raw_path):
        print(f"  [skip] raw slide not found: {raw_path}")
        return

    out_dir = os.path.join(STACKED_ROOT, label_name, slide_name)
    os.makedirs(out_dir, exist_ok=True)

    with TiffFile(raw_path) as tif:
        num_pages = len(tif.pages)
        base_idx = num_pages // 2
        base_w = tif.pages[base_idx].imagewidth
        base_h = tif.pages[base_idx].imagelength
        page_dims = [(p.imagewidth, p.imagelength) for p in tif.pages]

        crop_list = []
        for _, r in df.iterrows():
            out_path = os.path.join(out_dir, f"{r['cluster_id']}.tif")
            crop_list.append((int(r["abs_x"]), int(r["abs_y"]),
                              int(r["crop_w"]), int(r["crop_h"]), out_path))

        files_started, files_ok = set(), set()

        # PAGE-FIRST LOOP (read each pyramid page once)
        for pidx in tqdm(range(num_pages), desc=f"  {slide_name} pages", leave=False):
            pw, ph = page_dims[pidx]
            sx, sy = pw / base_w, ph / base_h

            use_full = (pw * ph) < FULL_PAGE_PIXEL_LIMIT
            full_img = None
            if use_full:
                try:
                    full_img = tif.pages[pidx].asarray()
                    if full_img.ndim == 2:
                        full_img = full_img[:, :, np.newaxis]
                    elif (full_img.ndim == 3 and full_img.shape[0] <= 4
                          and full_img.shape[0] < full_img.shape[1]):
                        full_img = np.moveaxis(full_img, 0, -1)
                except Exception:
                    use_full, full_img = False, None

            for (ax, ay, cw_base, ch_base, out_path) in crop_list:
                cx, cy = int(ax * sx), int(ay * sy)
                cw, ch = int(cw_base * sx), int(ch_base * sy)
                cw = min(cw, pw - cx)
                ch = min(ch, ph - cy)
                if cw <= 0 or ch <= 0:
                    continue
                try:
                    if use_full and full_img is not None:
                        tile = full_img[cy:cy + ch, cx:cx + cw].copy()
                        if tile.ndim == 2:
                            tile = tile[:, :, np.newaxis]
                        if tile.shape[-1] == 1:
                            tile = np.repeat(tile, 3, axis=-1)
                    else:
                        tile = extract_crop_strips(tif, pidx, cx, cy, cw, ch)

                    if out_path not in files_started:
                        imwrite(out_path, tile, photometric="rgb", compression="jpeg")
                        files_started.add(out_path)
                    else:
                        imwrite(out_path, tile, append=True, photometric="rgb", compression="jpeg")
                    files_ok.add(out_path)
                    del tile
                except Exception:
                    continue
            del full_img

        print(f"  -> {slide_name}: saved {len(files_ok)} stacked TIFFs")


def run_extraction():
    os.makedirs(STACKED_ROOT, exist_ok=True)
    manifests = sorted(glob.glob(os.path.join(MANIFEST_ROOT, "*", "*", "crop_manifest.csv")))
    if not manifests:
        raise SystemExit(f"No crop_manifest.csv found under {MANIFEST_ROOT}")
    print(f"Found {len(manifests)} manifest(s).")
    for mpath in manifests:
        slide_name = os.path.basename(os.path.dirname(mpath))
        label_name = os.path.basename(os.path.dirname(os.path.dirname(mpath)))
        stack_one_slide(mpath, label_name, slide_name)
    print("\nDone - all stacked TIFFs generated.")


if __name__ == "__main__":
    run_extraction()