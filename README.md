# 3D Cell Tumor/Normal Classification Pipeline

A five-stage pipeline that turns raw whole-slide images into a tumor-vs-normal
decision for each cell cluster, comparing 2D and 3D views of single cells.

## Labels come from **folder names**
Put tumor slides in a `tumor/` folder and normal slides in a `normal/` folder.

## Requirements
    numpy
    pandas
    scipy
    scikit-image
    scikit-learn
    tifffile
    opencv-python
    cellpose
    torch
    torchvision
    matplotlib
    tqdm
    
## Run in order
Edit the `USER CONFIG` block at the top of each script to set your folder paths,
then run:

    python 01_cell_cluster_detection_2d.py   # find cell clusters on slides
    python 02_stacked_crop_extraction.py     # stack pyramid layers into 3D crops
    python 03_cell_segmentation_3d.py        # 3D segment + export per-cell views
    python 04_cnn_training_validation.py     # train/compare CNNs
    python 05_cluster_level_fusion.py        # fuse cell scores to cluster decisions

## Folder layout
    raw_images/
      tumor/*.tif
      normal/*.tif
            |  (stage 1 -> 2 -> 3)
            v
    per_cell_images/<label>/<slide>/<cluster>/cell_00001/rgb_raw/
      1_middle_layer.tif      1 page   central XY plane
      2_xy_spaced_1.tif       3 pages  mid-1, mid, mid+1 planes
      3_triplanar_xy.tif      1 page
      3_triplanar_zy.tif      1 page
      3_triplanar_zx.tif      1 page
            |  (stage 4)
            v
    cnn_output/run_.../repeat_*/<set>/predictions.csv
            |  (stage 5)
            v
    cluster_fusion_output/

## Input requirements
- Raw slides: pyramidal RGB TIFF.
- predictions.csv (stage 4 output) columns:
  global_cell_id, slide, cluster, label, pred, prob_tumor.
