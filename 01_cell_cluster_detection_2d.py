"""
01_cell_cluster_detection_2d.py
===============================
Detect cell clusters on whole-slide TIFF images with Cellpose, apply a chain of
geometric / duplicate filters, and export cluster crops plus a coordinate
manifest that stage 02 consumes.

CLASS LABEL RULE
    The label is decided ONLY by the folder a slide sits in:
        RAW_DIRS = {"tumor": <folder>, "normal": <folder>}
    File names can be anything.

OUTPUT (per slide)
    <OUTPUT_ROOT>/<label>/<slide>/<cluster_id>.tif   base-layer cluster crop
    <OUTPUT_ROOT>/<label>/<slide>/crop_manifest.csv  coordinates for stage 02
    <OUTPUT_ROOT>/<label>/<slide>/cell_annotations.csv per-cell measurements

Requirements: numpy, tifffile, cellpose, scikit-image, networkx, scipy, pandas, tqdm
"""

import os
import gc
import glob

import numpy as np
import pandas as pd
import networkx as nx
from tifffile import TiffFile, imwrite
from cellpose import models
from skimage.measure import regionprops
from scipy.spatial.distance import pdist, squareform
from tqdm import tqdm

# ============================= USER CONFIG =============================
RAW_DIRS = {
    "tumor":  "path/to/raw_images/tumor",
    "normal": "path/to/raw_images/normal",
}
OUTPUT_ROOT = "path/to/01_cluster_crops"

# Cellpose detection parameters per class (unchanged core values)
CP_PARAMS = {
    "tumor":  {"diam": 60, "flow_th": 0.1, "cellprob_th": 0.9, "min_sz": 1350, "max_cell_area": 4000},
    "normal": {"diam": 40, "flow_th": 0.1, "cellprob_th": 0.9, "min_sz": 900,  "max_cell_area": 4000},
}

USE_GPU = True

# Search area = central fraction of the slide
center_frac = 1.0 / 3
large_tile_size = 4096

# Filters (identical logic to the original pipeline)
cluster_dist_thresh = 150               # FILTER 1: max spacing to join cells into a cluster
min_cluster_size = 5                    # FILTER 2: minimum cells per cluster
edge_margin = 200                       # FILTER 3: drop clusters near the tile edge
# FILTER 4 = max_cell_area (from CP_PARAMS)
duplicate_cluster_centroid_thresh = 50  # FILTER 5: de-duplicate clusters
duplicate_cell_centroid_thresh = 50     # FILTER 6: de-duplicate cells
crop_padding = 50                       # padding around a cluster crop
# ======================================================================


def extract_crop(input_path, layer_index, x_offset, y_offset, width, height):
    """Extract a rectangular crop from a TIFF by reading only the needed strips."""
    with TiffFile(input_path) as tif:
        page = tif.pages[layer_index]
        jpegtables = None
        if 347 in page.tags:
            jpegtables = page.tags[347].value
        elif 347 in tif.pages[0].tags:
            jpegtables = tif.pages[0].tags[347].value
        else:
            raise ValueError("No JPEGTables found")

        imagewidth = page.imagewidth
        imagelength = page.imagelength
        samplesperpixel = page.samplesperpixel
        dtype = page.dtype
        rowsperstrip = page.rowsperstrip
        dataoffsets = page.dataoffsets
        databytecounts = page.databytecounts
        nstrips = len(dataoffsets)

        if x_offset + width > imagewidth or y_offset + height > imagelength:
            raise ValueError(
                f"Crop exceeds image bounds: x:{x_offset}+{width} vs W:{imagewidth}, "
                f"y:{y_offset}+{height} vs H:{imagelength}"
            )

        crop_data = np.zeros((height, width, samplesperpixel), dtype=dtype)
        fh = tif.filehandle
        crop_row = 0
        for strip_idx in range(nstrips):
            strip_row_start = strip_idx * rowsperstrip
            strip_row_end = min(strip_row_start + rowsperstrip, imagelength)
            if strip_row_end <= y_offset or strip_row_start >= y_offset + height:
                continue
            fh.seek(dataoffsets[strip_idx])
            compressed = fh.read(databytecounts[strip_idx])
            decoded = page.decode(compressed, strip_idx, jpegtables=jpegtables)[0]
            strip_h = strip_row_end - strip_row_start
            decoded = decoded.reshape((strip_h, imagewidth, samplesperpixel))

            ov_start = max(strip_row_start, y_offset)
            ov_end = min(strip_row_end, y_offset + height)
            ov_h = ov_end - ov_start
            rs = ov_start - strip_row_start
            crop_data[crop_row:crop_row + ov_h, :, :] = \
                decoded[rs:rs + ov_h, x_offset:x_offset + width, :]
            crop_row += ov_h
            del decoded

        if crop_data.shape[-1] == 1:
            crop_data = np.repeat(crop_data, 3, axis=-1)
        return crop_data


def measure_cell(prop):
    """Extract all measurements from a single regionprops object."""
    return {
        "area_px": prop.area,
        "equivalent_diameter_px": round(prop.equivalent_diameter, 2),
        "major_axis_px": round(prop.major_axis_length, 2),
        "minor_axis_px": round(prop.minor_axis_length, 2),
        "perimeter_px": round(prop.perimeter, 2),
        "eccentricity": round(prop.eccentricity, 4),
        "solidity": round(prop.solidity, 4),
        "bbox_height_px": prop.bbox[2] - prop.bbox[0],
        "bbox_width_px": prop.bbox[3] - prop.bbox[1],
    }


def process_slide(input_path, label_name, cp, model):
    """Run detection + filtering on one whole-slide file. Returns (manifest, annotations)."""
    slide_name = os.path.splitext(os.path.basename(input_path))[0]
    max_cell_area = cp.get("max_cell_area")

    with TiffFile(input_path) as tif:
        num_pages = len(tif.pages)
        middle_index = num_pages // 2
        page = tif.pages[middle_index]
        full_width = page.imagewidth
        full_height = page.imagelength

    search_x0 = int((1 - center_frac) / 2 * full_width)
    search_x1 = int((1 + center_frac) / 2 * full_width)
    search_y0 = int((1 - center_frac) / 2 * full_height)
    search_y1 = int((1 + center_frac) / 2 * full_height)

    slide_out = os.path.join(OUTPUT_ROOT, label_name, slide_name)
    os.makedirs(slide_out, exist_ok=True)

    print(f"\n{'=' * 60}\nProcessing {slide_name} ({label_name})  {full_width}x{full_height}")

    manifest = []
    annotations = []
    accepted_cluster_centroids = []
    annotated_cell_centroids = []

    step_large = large_tile_size - (large_tile_size // 4)

    y_large = search_y0
    while y_large < search_y1:
        x_large = search_x0
        while x_large < search_x1:
            large_w = min(large_tile_size, search_x1 - x_large)
            large_h = min(large_tile_size, search_y1 - y_large)

            try:
                large_img = extract_crop(input_path, middle_index,
                                         x_large, y_large, large_w, large_h)
            except Exception as e:
                print(f"    [ERROR] crop failed: {e}")
                x_large += step_large
                continue

            try:
                masks, flows, styles = model.eval(
                    large_img, diameter=cp["diam"], flow_threshold=cp["flow_th"],
                    cellprob_threshold=cp["cellprob_th"], min_size=cp["min_sz"],
                )
            except Exception as e:
                print(f"    [ERROR] Cellpose eval failed: {e}")
                del large_img; gc.collect(); x_large += step_large; continue

            props = regionprops(masks)
            if len(props) == 0:
                del large_img, masks, flows, styles, props
                gc.collect(); x_large += step_large; continue

            centroids = np.array([p.centroid for p in props])

            # FILTER 1: build clusters via graph connectivity
            if cluster_dist_thresh is not None and len(centroids) > 1:
                dists = squareform(pdist(centroids))
                G = nx.Graph(); G.add_nodes_from(range(len(centroids)))
                ci, cj = np.where((dists < cluster_dist_thresh) & (dists > 0))
                for ii, jj in zip(ci, cj):
                    if ii < jj:
                        G.add_edge(ii, jj)
                components = list(nx.connected_components(G))
            elif len(centroids) == 1:
                components = [{0}]
            else:
                components = [{i} for i in range(len(centroids))]

            for comp in components:
                # FILTER 2: minimum cluster size
                if min_cluster_size is not None and len(comp) < min_cluster_size:
                    continue

                cluster_indices = list(comp)
                cluster_props = [props[i] for i in cluster_indices]
                cluster_cent_arr = centroids[cluster_indices]

                minr = min(p.bbox[0] for p in cluster_props)
                minc = min(p.bbox[1] for p in cluster_props)
                maxr = max(p.bbox[2] for p in cluster_props)
                maxc = max(p.bbox[3] for p in cluster_props)
                cluster_centroid = np.mean(cluster_cent_arr, axis=0)

                # FILTER 3: edge margin
                if edge_margin is not None:
                    if (minr < edge_margin or minc < edge_margin or
                            maxr > large_h - edge_margin or maxc > large_w - edge_margin):
                        continue

                abs_cent = (y_large + cluster_centroid[0], x_large + cluster_centroid[1])

                # FILTER 5: duplicate cluster centroid
                if duplicate_cluster_centroid_thresh is not None:
                    if any(((abs_cent[0] - ec[0]) ** 2 + (abs_cent[1] - ec[1]) ** 2) ** 0.5
                           < duplicate_cluster_centroid_thresh
                           for ec in accepted_cluster_centroids):
                        continue
                accepted_cluster_centroids.append(abs_cent)

                crop_r0 = max(0, minr - crop_padding)
                crop_c0 = max(0, minc - crop_padding)
                crop_r1 = min(large_h, maxr + crop_padding)
                crop_c1 = min(large_w, maxc + crop_padding)
                crop_img = large_img[crop_r0:crop_r1, crop_c0:crop_c1, :]
                crop_h, crop_w = crop_img.shape[:2]
                abs_crop_x = x_large + crop_c0
                abs_crop_y = y_large + crop_r0

                new_cells = 0
                crop_new_centroids = []
                crop_cell_annots = []

                for cell_i, prop in enumerate(cluster_props, 1):
                    meas = measure_cell(prop)

                    # FILTER 4: max cell area
                    if max_cell_area is not None and prop.area > max_cell_area:
                        continue

                    cell_abs_cent = (y_large + prop.centroid[0], x_large + prop.centroid[1])

                    # FILTER 6: duplicate cell centroid
                    if duplicate_cell_centroid_thresh is not None:
                        if any(((cell_abs_cent[0] - ec[0]) ** 2 + (cell_abs_cent[1] - ec[1]) ** 2) ** 0.5
                               < duplicate_cell_centroid_thresh
                               for ec in annotated_cell_centroids):
                            continue

                    new_cells += 1
                    crop_new_centroids.append(cell_abs_cent)
                    crop_cell_annots.append({
                        "slide": slide_name, "label": label_name,
                        "crop_abs_x": abs_crop_x, "crop_abs_y": abs_crop_y,
                        "crop_w": crop_w, "crop_h": crop_h,
                        "cell_index": cell_i,
                        "abs_centroid_y": round(cell_abs_cent[0], 2),
                        "abs_centroid_x": round(cell_abs_cent[1], 2),
                        "cluster_size": len(comp), **meas,
                    })

                if new_cells == 0:
                    del crop_img; gc.collect(); continue

                annotated_cell_centroids.extend(crop_new_centroids)
                annotations.extend(crop_cell_annots)

                cluster_id = f"x{abs_crop_x}_y{abs_crop_y}_{crop_w}x{crop_h}"
                out_path = os.path.join(slide_out, f"{cluster_id}.tif")
                imwrite(out_path, crop_img)

                manifest.append({
                    "slide": slide_name, "label": label_name,
                    "raw_path": os.path.abspath(input_path),
                    "cluster_id": cluster_id,
                    "abs_x": abs_crop_x, "abs_y": abs_crop_y,
                    "crop_w": crop_w, "crop_h": crop_h,
                    "cluster_cells": len(comp), "new_cells": new_cells,
                })
                print(f"    [SAVE] {cluster_id}  new_cells={new_cells}")
                del crop_img; gc.collect()

            del large_img, masks, flows, styles, props
            gc.collect()
            x_large += step_large
        y_large += step_large

    if manifest:
        pd.DataFrame(manifest).to_csv(os.path.join(slide_out, "crop_manifest.csv"), index=False)
    if annotations:
        pd.DataFrame(annotations).to_csv(os.path.join(slide_out, "cell_annotations.csv"), index=False)
    print(f"  Finished {slide_name}: {len(manifest)} cluster crops saved")
    return manifest, annotations


def run_detection():
    os.makedirs(OUTPUT_ROOT, exist_ok=True)
    model = models.CellposeModel(gpu=USE_GPU)
    for label_name, raw_dir in RAW_DIRS.items():
        if not os.path.isdir(raw_dir):
            print(f"[skip] missing folder: {raw_dir}")
            continue
        cp = CP_PARAMS[label_name]
        tif_files = sorted(glob.glob(os.path.join(raw_dir, "*.tif")))
        print(f"\n### CLASS '{label_name}': {len(tif_files)} slide(s)")
        for f in tqdm(tif_files, desc=f"{label_name}"):
            try:
                process_slide(f, label_name, cp, model)
            except Exception as e:
                print(f"  [ERROR] {f}: {e}")
    print("\nDone - all cluster crops + manifests generated.")


if __name__ == "__main__":
    run_detection()