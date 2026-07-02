"""
04_cnn_training_validation.py
=============================
Train/validate CNNs to classify single cells as tumor vs normal, comparing
several 2D/3D image representations across repeated grouped train/val/test
splits, and export metrics, ROC plots, and paired statistical comparisons.

CLASS LABEL RULE
    Cells are discovered by walking:
        <DATA_ROOT>/<label>/<slide>/<cluster>/cell_XXXXX/<VARIANT_FOLDER>/*.tif
    label is 'tumor' -> 1 or 'normal' -> 0. slide / cluster / cell can be any name.

Requirements: numpy, pandas, tifffile, pillow, torch, scikit-learn, scipy,
              matplotlib, seaborn, openpyxl
"""

import os
import re
import json
import copy
import math
import random
import warnings
import traceback
from datetime import datetime

import numpy as np
import pandas as pd
import tifffile
from PIL import Image

import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import Dataset, DataLoader

from sklearn.model_selection import GroupShuffleSplit, train_test_split
from sklearn.metrics import (
    accuracy_score, balanced_accuracy_score, precision_score, recall_score,
    f1_score, matthews_corrcoef, roc_auc_score, confusion_matrix, roc_curve, auc,
)
from scipy import stats as sstats

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import seaborn as sns

warnings.filterwarnings("ignore")

# ============================= USER CONFIG =============================
DATA_ROOT = "path/to/per_cell_images"       # stage 03 output (has tumor/ and normal/)
OUTPUT_ROOT = "path/to/cnn_output"
VARIANT_FOLDER = "rgb_raw"
LABEL_DIRS = {"normal": 0, "tumor": 1}

SELECTED_SETS = [
    "1_middle_layer",
    "2_xy_spaced_1",
    "3_triplanar_early",
    "3_triplanar_mid",
    "3_triplanar_late",
]
DISPLAY_NAMES = {
    "1_middle_layer":    "Central XY Plane",
    "2_xy_spaced_1":     "Adjacent XY Planes",
    "3_triplanar_early": "Tri-Planar Views (Early Fusion)",
    "3_triplanar_mid":   "Tri-Planar Views (Mid Fusion)",
    "3_triplanar_late":  "Tri-Planar Views (Late Fusion)",
}

IMG_SIZE = 64
PRESERVE_ASPECT_RATIO = True
NORM_DIVISOR = 255.0

BATCH_SIZE = 16
EPOCHS = 15
LR = 1e-3
WD = 1e-4
PATIENCE = 5
SCHED_PATIENCE = 3

TRAIN_R, VAL_R, TEST_R = 0.60, 0.20, 0.20
SEED = 42
REPEATS = 40
MODEL_WIDTH = 8

SPLIT_BY_CLUSTER = True          # True -> group split by cluster; False -> by cell
NUM_WORKERS = 0
PIN_MEMORY = False
# ======================================================================

SPLIT_MODE = "cluster" if SPLIT_BY_CLUSTER else "cell"


def _vf(name):
    return os.path.join(VARIANT_FOLDER, name)


_TRIPLANAR_BRANCHES = [
    dict(name="xy", files=[_vf("3_triplanar_xy.tif")], target_pages=1),
    dict(name="zy", files=[_vf("3_triplanar_zy.tif")], target_pages=1),
    dict(name="zx", files=[_vf("3_triplanar_zx.tif")], target_pages=1),
]

IMAGE_SETS = {
    "1_middle_layer": dict(files=[_vf("1_middle_layer.tif")], mode="single", target_pages=1,
                           desc="Single central XY plane"),
    "2_xy_spaced_1": dict(files=[_vf("2_xy_spaced_1.tif")], mode="single", target_pages=3,
                          desc="Three adjacent XY planes"),
    "3_triplanar_early": dict(mode="triplanar_stacked", fusion="early", branches=_TRIPLANAR_BRANCHES,
                              desc="Orthogonal XY/ZY/ZX views, EARLY fusion"),
    "3_triplanar_mid": dict(mode="triplanar_stacked", fusion="mid", branches=_TRIPLANAR_BRANCHES,
                            desc="Orthogonal XY/ZY/ZX views, MID fusion"),
    "3_triplanar_late": dict(mode="triplanar_stacked", fusion="late", branches=_TRIPLANAR_BRANCHES,
                             desc="Orthogonal XY/ZY/ZX views, LATE fusion"),
}


# ------------------------------- utils -------------------------------
def disp(name):
    return DISPLAY_NAMES.get(name, name.replace("_", " ").title())


def _to_filename(text, ext=".png"):
    s = re.sub(r"[^a-z0-9]+", "_", text.strip().lower())
    return re.sub(r"_+", "_", s).strip("_") + ext


def set_seed(seed):
    random.seed(seed); np.random.seed(seed); torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False


def device_auto():
    if torch.cuda.is_available():
        return torch.device("cuda")
    if hasattr(torch.backends, "mps") and torch.backends.mps.is_available():
        return torch.device("mps")
    return torch.device("cpu")


def ensure_dir(p):
    os.makedirs(p, exist_ok=True)


def count_params(model):
    return int(sum(p.numel() for p in model.parameters() if p.requires_grad))


# ---------------------------- discovery ------------------------------
def discover_cells(data_root):
    """Walk <data_root>/<label>/<slide>/<cluster>/cell_*/  and return cell dicts."""
    cells = []
    for label_name, label in LABEL_DIRS.items():
        base = os.path.join(data_root, label_name)
        if not os.path.isdir(base):
            continue
        for slide in sorted(os.listdir(base)):
            sdir = os.path.join(base, slide)
            if not os.path.isdir(sdir):
                continue
            for cluster in sorted(os.listdir(sdir)):
                cdir = os.path.join(sdir, cluster)
                if not os.path.isdir(cdir):
                    continue
                for cell in sorted(os.listdir(cdir)):
                    cell_dir = os.path.join(cdir, cell)
                    if not (cell.startswith("cell_") and os.path.isdir(cell_dir)):
                        continue
                    cells.append(dict(
                        cell_id=cell,
                        global_cell_id=f"{label_name}|{slide}|{cluster}|{cell}",
                        cell_dir=cell_dir,
                        cluster=cluster,
                        global_cluster_id=f"{label_name}|{slide}|{cluster}",
                        slide=f"{label_name}|{slide}",
                        label=label, label_name=label_name,
                    ))
    return cells


def collect_required_files(selected_sets, image_sets):
    files = set()
    for s in selected_sets:
        cfg = image_sets[s]
        if cfg.get("mode") == "triplanar_stacked":
            for br in cfg["branches"]:
                files.update(br["files"])
        else:
            files.update(cfg["files"])
    return files


def filter_cells_with_files(cells, required_files):
    kept = [c for c in cells
            if all(os.path.isfile(os.path.join(c["cell_dir"], f)) for f in required_files)]
    return kept


# ---------------------------- augmentation ---------------------------
def aug_flip_2bit(t):
    if random.random() > 0.5:
        t = torch.flip(t, dims=[-1])
    if random.random() > 0.5:
        t = torch.flip(t, dims=[-2])
    return t


def aug_flip_triplanar_coherent(v):
    if random.random() > 0.5:
        v["xy"] = torch.flip(v["xy"], dims=[-1]); v["zx"] = torch.flip(v["zx"], dims=[-1])
    if random.random() > 0.5:
        v["xy"] = torch.flip(v["xy"], dims=[-2]); v["zy"] = torch.flip(v["zy"], dims=[-1])
    return v


# ------------------------------- TIFF I/O ----------------------------
def read_tif_rgb(path):
    im = tifffile.imread(path).astype(np.float32)
    if im.ndim == 2:
        return np.stack([im, im, im], axis=0)
    if im.ndim == 3:
        if im.shape[-1] in (3, 4):
            return im[:, :, :3].transpose(2, 0, 1)
        P, H, W = im.shape
        out = np.empty((P * 3, H, W), dtype=np.float32)
        for p in range(P):
            out[p * 3 + 0] = im[p]; out[p * 3 + 1] = im[p]; out[p * 3 + 2] = im[p]
        return out
    if im.ndim == 4:
        P, H, W, C = im.shape
        return im[:, :, :, :3].transpose(0, 3, 1, 2).reshape(P * 3, H, W)
    raise ValueError(f"Unexpected TIFF shape {im.shape} for {path}")


def resample_pages(img, target_pages):
    C, H, W = img.shape
    actual = C // 3
    if C % 3 != 0:
        img = img[:actual * 3]
    if actual == target_pages:
        return img
    if actual <= 0:
        return np.zeros((target_pages * 3, H, W), dtype=np.float32)
    if actual == 1:
        return np.tile(img, (target_pages, 1, 1))
    img4 = img.reshape(actual, 3, H, W)
    src = np.linspace(0, actual - 1, target_pages)
    lo = np.floor(src).astype(int)
    hi = np.minimum(lo + 1, actual - 1)
    frac = (src - lo).astype(np.float32).reshape(-1, 1, 1, 1)
    out = img4[lo] * (1 - frac) + img4[hi] * frac
    return out.reshape(target_pages * 3, H, W).astype(np.float32)


def resize_chw(im, sz, preserve_aspect=False):
    C, H, W = im.shape
    if preserve_aspect and H != W:
        d = max(H, W)
        pad = np.zeros((C, d, d), dtype=im.dtype)
        y0 = (d - H) // 2; x0 = (d - W) // 2
        pad[:, y0:y0 + H, x0:x0 + W] = im
        im = pad
    out = np.empty((C, sz, sz), dtype=np.float32)
    for c in range(C):
        out[c] = np.asarray(
            Image.fromarray(im[c], mode="F").resize((sz, sz), Image.BILINEAR),
            dtype=np.float32)
    return out


# ------------------------------- datasets ----------------------------
class CellDataset(Dataset):
    def __init__(self, cells, cfg, sz=64, augment=False):
        self.cells = cells; self.cfg = cfg; self.sz = sz; self.augment = augment
        self.target_pages = cfg.get("target_pages", None)

    def __len__(self):
        return len(self.cells)

    def __getitem__(self, idx):
        c = self.cells[idx]
        img = read_tif_rgb(os.path.join(c["cell_dir"], self.cfg["files"][0]))
        if self.target_pages is not None:
            img = resample_pages(img, self.target_pages)
        img = resize_chw(img, self.sz, PRESERVE_ASPECT_RATIO) / NORM_DIVISOR
        t = torch.from_numpy(img).float()
        if self.augment:
            t = aug_flip_2bit(t)
        return t, int(c["label"])


class TriplanarStackedDataset(Dataset):
    VIEW_ORDER = ("xy", "zy", "zx")

    def __init__(self, cells, branch_cfgs, sz=64, augment=False):
        self.cells = cells; self.sz = sz; self.augment = augment
        self.branch_by_name = {b["name"]: b for b in branch_cfgs}
        missing = [v for v in self.VIEW_ORDER if v not in self.branch_by_name]
        if missing:
            raise ValueError(f"Triplanar branches missing: {missing}")

    def __len__(self):
        return len(self.cells)

    def __getitem__(self, idx):
        c = self.cells[idx]; views = {}
        for name in self.VIEW_ORDER:
            b = self.branch_by_name[name]
            img = read_tif_rgb(os.path.join(c["cell_dir"], b["files"][0]))
            tp = b.get("target_pages", None)
            if tp is not None:
                img = resample_pages(img, tp)
            img = resize_chw(img, self.sz, PRESERVE_ASPECT_RATIO) / NORM_DIVISOR
            views[name] = torch.from_numpy(img).float()
        if self.augment:
            views = aug_flip_triplanar_coherent(views)
        x = torch.cat([views[n] for n in self.VIEW_ORDER], dim=0)
        return x, int(c["label"])


# ------------------------------- models ------------------------------
def conv_block(ci, co):
    return nn.Sequential(
        nn.Conv2d(ci, co, 3, padding=1, bias=False), nn.BatchNorm2d(co), nn.ReLU(inplace=True),
        nn.Conv2d(co, co, 3, padding=1, bias=False), nn.BatchNorm2d(co), nn.ReLU(inplace=True),
        nn.MaxPool2d(2), nn.Dropout2d(0.25),
    )


def make_head(in_ch, width, n_cls):
    wh = width * 8
    return nn.Sequential(
        nn.Conv2d(in_ch, wh, 3, padding=1, bias=False), nn.BatchNorm2d(wh), nn.ReLU(inplace=True),
        nn.AdaptiveAvgPool2d(4), nn.Flatten(), nn.Dropout(0.5),
        nn.Linear(wh * 4 * 4, 256), nn.ReLU(inplace=True), nn.Dropout(0.5), nn.Linear(256, n_cls),
    )


class CellCNN(nn.Module):
    def __init__(self, in_ch, n_cls=2, width=8):
        super().__init__()
        w1, w2, w3 = width, width * 2, width * 4
        self.features = nn.Sequential(conv_block(in_ch, w1), conv_block(w1, w2), conv_block(w2, w3))
        self.head = make_head(w3, width, n_cls)

    def forward(self, x):
        return self.head(self.features(x))


class TriplanarFusionCNN(nn.Module):
    """Early / Mid / Late fusion for tri-planar views (comparable param counts)."""
    def __init__(self, fusion="early", channels_per_view=3, n_views=3,
                 n_cls=2, width=8, early_use_view_adapter=True):
        super().__init__()
        if fusion not in ("early", "mid", "late"):
            raise ValueError(f"Unknown fusion: {fusion}")
        self.fusion = fusion
        self.channels_per_view = channels_per_view
        self.n_views = n_views
        w1, w2, w3 = width, width * 2, width * 4

        if fusion == "early":
            if early_use_view_adapter:
                self.view_adapter = nn.ModuleList([
                    nn.Sequential(nn.Conv2d(channels_per_view, channels_per_view, 1, bias=False),
                                  nn.BatchNorm2d(channels_per_view)) for _ in range(n_views)])
            else:
                self.view_adapter = None
            self.stem = None
            self.trunk = nn.Sequential(conv_block(channels_per_view * n_views, w1),
                                       conv_block(w1, w2), conv_block(w2, w3))
        elif fusion == "mid":
            self.view_adapter = None
            self.stem = nn.ModuleList([conv_block(channels_per_view, w1) for _ in range(n_views)])
            self.trunk = nn.Sequential(conv_block(w1 * n_views, w2), conv_block(w2, w3))
        else:  # late
            pv = max(2, int(round(width / math.sqrt(n_views))))
            self.view_adapter = None
            self.stem = nn.ModuleList([
                nn.Sequential(conv_block(channels_per_view, pv), conv_block(pv, pv * 2),
                              conv_block(pv * 2, pv * 4)) for _ in range(n_views)])
            self.trunk = nn.Sequential(nn.Conv2d(pv * 4 * n_views, w3, 1, bias=False),
                                       nn.BatchNorm2d(w3), nn.ReLU(inplace=True))
        self.head = make_head(w3, width, n_cls)

    def forward(self, x):
        if self.fusion == "early":
            if self.view_adapter is not None:
                views = torch.split(x, self.channels_per_view, dim=1)
                x = torch.cat([self.view_adapter[i](v) for i, v in enumerate(views)], dim=1)
            x = self.trunk(x)
        else:
            views = torch.split(x, self.channels_per_view, dim=1)
            feats = [self.stem[i](v) for i, v in enumerate(views)]
            x = torch.cat(feats, dim=1)
            if self.trunk is not None:
                x = self.trunk(x)
        return self.head(x)


# ------------------------------- splitting ---------------------------
def has_two_classes(cells):
    return len(set(c["label"] for c in cells)) == 2


def compute_class_weights(cells):
    n0 = sum(1 for c in cells if c["label"] == 0)
    n1 = sum(1 for c in cells if c["label"] == 1)
    if n0 == 0 or n1 == 0:
        return torch.ones(2, dtype=torch.float32)
    total = n0 + n1
    return torch.tensor([total / (2.0 * n0), total / (2.0 * n1)], dtype=torch.float32)


def _group_key(cell, split_mode):
    if split_mode == "slide":
        return cell["slide"]
    if split_mode == "cluster":
        return cell.get("global_cluster_id", cell["cluster"])
    raise ValueError(split_mode)


def split_train_val_test(cells, seed, split_mode):
    if not math.isclose(TRAIN_R + VAL_R + TEST_R, 1.0, abs_tol=1e-6):
        raise ValueError("ratios must sum to 1")
    labels = np.array([c["label"] for c in cells])

    if split_mode in ("slide", "cluster"):
        groups = np.array([_group_key(c, split_mode) for c in cells])
        gss1 = GroupShuffleSplit(n_splits=1, test_size=TEST_R, random_state=seed)
        tv_idx, test_idx = next(gss1.split(np.arange(len(cells)), labels, groups))
        tv = [cells[i] for i in tv_idx]
        test_cells = [cells[i] for i in test_idx]
        tv_labels = np.array([c["label"] for c in tv])
        tv_groups = np.array([_group_key(c, split_mode) for c in tv])
        val_frac = VAL_R / (TRAIN_R + VAL_R)
        gss2 = GroupShuffleSplit(n_splits=1, test_size=val_frac, random_state=seed + 17)
        tr_sub, val_sub = next(gss2.split(np.arange(len(tv)), tv_labels, tv_groups))
        train_cells = [tv[i] for i in tr_sub]
        val_cells = [tv[i] for i in val_sub]
    else:
        idx = np.arange(len(cells))
        tv_idx, test_idx = train_test_split(idx, test_size=TEST_R, stratify=labels, random_state=seed)
        val_frac = VAL_R / (TRAIN_R + VAL_R)
        train_idx, val_idx = train_test_split(
            tv_idx, test_size=val_frac, stratify=labels[tv_idx], random_state=seed + 17)
        train_cells = [cells[i] for i in train_idx]
        val_cells = [cells[i] for i in val_idx]
        test_cells = [cells[i] for i in test_idx]

    if split_mode in ("slide", "cluster"):
        g_tr = set(_group_key(c, split_mode) for c in train_cells)
        g_va = set(_group_key(c, split_mode) for c in val_cells)
        g_te = set(_group_key(c, split_mode) for c in test_cells)
        assert g_tr.isdisjoint(g_va) and g_tr.isdisjoint(g_te) and g_va.isdisjoint(g_te)

    return train_cells, val_cells, test_cells


def print_split_summary(name, cells):
    n0 = sum(1 for c in cells if c["label"] == 0)
    n1 = sum(1 for c in cells if c["label"] == 1)
    clusters = len(set(c.get("global_cluster_id", c["cluster"]) for c in cells))
    print(f"  {name:>5s}: {len(cells):5d} cells (N={n0}, T={n1}), clusters={clusters}")


# ------------------------------- train/eval --------------------------
def compute_metrics(y_true, y_pred, y_prob):
    y_true = np.asarray(y_true); y_pred = np.asarray(y_pred); y_prob = np.asarray(y_prob)
    m = dict(
        accuracy=float(accuracy_score(y_true, y_pred)),
        balanced_acc=float(balanced_accuracy_score(y_true, y_pred)),
        precision=float(precision_score(y_true, y_pred, zero_division=0)),
        recall=float(recall_score(y_true, y_pred, zero_division=0)),
        sensitivity=float(recall_score(y_true, y_pred, zero_division=0)),
        specificity=float(((y_pred == 0) & (y_true == 0)).sum() / max(1, (y_true == 0).sum())),
        f1_score=float(f1_score(y_true, y_pred, zero_division=0)),
        mcc=float(matthews_corrcoef(y_true, y_pred)) if len(set(y_true)) > 1 else float("nan"),
    )
    try:
        m["auc_roc"] = float(roc_auc_score(y_true, y_prob))
    except ValueError:
        m["auc_roc"] = float("nan")
    return m


def train_one_epoch(model, loader, criterion, optimizer, device):
    model.train(); tl = 0.0; tc = 0; tn = 0
    for x, y in loader:
        x, y = x.to(device), y.to(device)
        optimizer.zero_grad()
        logits = model(x); loss = criterion(logits, y)
        loss.backward(); optimizer.step()
        tl += float(loss.item()) * y.size(0)
        tc += int((logits.argmax(1) == y).sum().item()); tn += int(y.size(0))
    return tl / max(1, tn), tc / max(1, tn)


@torch.no_grad()
def evaluate(model, loader, criterion, device):
    model.eval(); tl = 0.0; tn = 0
    yt, yp, ypr = [], [], []
    for x, y in loader:
        x, y = x.to(device), y.to(device)
        logits = model(x); loss = criterion(logits, y)
        prob = torch.softmax(logits, 1)[:, 1]; pred = logits.argmax(1)
        tl += float(loss.item()) * y.size(0); tn += int(y.size(0))
        yt.extend(y.cpu().numpy().tolist())
        yp.extend(pred.cpu().numpy().tolist())
        ypr.extend(prob.cpu().numpy().tolist())
    return tl / max(1, tn), np.asarray(yt), np.asarray(yp), np.asarray(ypr)


def infer_in_channels(cfg, sample_cell):
    if cfg.get("mode") == "triplanar_stacked":
        return sum(int(b.get("target_pages", 1)) * 3 for b in cfg["branches"])
    raw = read_tif_rgb(os.path.join(sample_cell["cell_dir"], cfg["files"][0]))
    n_pages = max(1, raw.shape[0] // 3)
    return int(cfg.get("target_pages", n_pages)) * 3


def make_dataset(cells, cfg, augment):
    if cfg.get("mode") == "triplanar_stacked":
        return TriplanarStackedDataset(cells, cfg["branches"], sz=IMG_SIZE, augment=augment)
    return CellDataset(cells, cfg, sz=IMG_SIZE, augment=augment)


def build_model(cfg, in_ch, device):
    if cfg.get("mode") == "triplanar_stacked":
        n_views = len(cfg["branches"])
        model = TriplanarFusionCNN(fusion=cfg.get("fusion", "early"),
                                   channels_per_view=in_ch // n_views, n_views=n_views,
                                   n_cls=2, width=MODEL_WIDTH, early_use_view_adapter=True)
    else:
        model = CellCNN(in_ch=in_ch, n_cls=2, width=MODEL_WIDTH)
    return model.to(device)


def save_training_history(history, path):
    epochs = history["epoch"]
    fig, axes = plt.subplots(1, 3, figsize=(15, 4))
    axes[0].plot(epochs, history["train_loss"], label="Train")
    axes[0].plot(epochs, history["val_loss"], label="Validation")
    axes[0].set_xlabel("Epoch"); axes[0].set_ylabel("Loss"); axes[0].legend(); axes[0].grid(True, alpha=0.3)
    axes[1].plot(epochs, history["train_acc"], label="Train")
    axes[1].plot(epochs, history["val_acc"], label="Validation")
    axes[1].set_xlabel("Epoch"); axes[1].set_ylabel("Accuracy"); axes[1].legend(); axes[1].grid(True, alpha=0.3)
    axes[2].plot(epochs, history["val_auc"], label="Validation AUC")
    axes[2].set_xlabel("Epoch"); axes[2].set_ylabel("AUC"); axes[2].set_ylim(0, 1.05)
    axes[2].legend(); axes[2].grid(True, alpha=0.3)
    plt.tight_layout(); plt.savefig(path, dpi=150); plt.close()


def save_confusion_matrix(y_true, y_pred, path):
    cm = confusion_matrix(y_true, y_pred, labels=[0, 1])
    plt.figure(figsize=(5, 4))
    sns.heatmap(cm, annot=True, fmt="d", cmap="Blues",
                xticklabels=["Normal", "Tumor"], yticklabels=["Normal", "Tumor"])
    plt.xlabel("Predicted"); plt.ylabel("Actual")
    plt.tight_layout(); plt.savefig(path, dpi=150); plt.close()


def train_image_set(sname, cfg, train_cells, val_cells, test_cells, out_dir, seed):
    print(f"\n  -- Training {disp(sname)} --  {cfg['desc']}")
    ensure_dir(out_dir); set_seed(seed)
    device = device_auto()
    if not has_two_classes(train_cells):
        print("     skipped: train has only one class"); return None

    ds_train = make_dataset(train_cells, cfg, augment=True)
    ds_val = make_dataset(val_cells, cfg, augment=False)
    ds_test = make_dataset(test_cells, cfg, augment=False)
    bs = min(BATCH_SIZE, len(ds_train))
    ld_train = DataLoader(ds_train, batch_size=bs, shuffle=True, num_workers=NUM_WORKERS, pin_memory=PIN_MEMORY)
    ld_val = DataLoader(ds_val, batch_size=bs, shuffle=False, num_workers=NUM_WORKERS, pin_memory=PIN_MEMORY)
    ld_test = DataLoader(ds_test, batch_size=bs, shuffle=False, num_workers=NUM_WORKERS, pin_memory=PIN_MEMORY)

    in_ch = infer_in_channels(cfg, train_cells[0])
    model = build_model(cfg, in_ch, device)
    n_params = count_params(model)

    cw = compute_class_weights(train_cells).to(device)
    criterion = nn.CrossEntropyLoss(weight=cw)
    optimizer = optim.Adam(model.parameters(), lr=LR, weight_decay=WD)
    scheduler = optim.lr_scheduler.ReduceLROnPlateau(optimizer, mode="min", factor=0.5, patience=SCHED_PATIENCE)
    fusion_tag = cfg.get("fusion", "-") if cfg.get("mode") == "triplanar_stacked" else "-"
    print(f"     in_ch={in_ch}, fusion={fusion_tag}, params={n_params:,}, "
          f"train/val/test={len(ds_train)}/{len(ds_val)}/{len(ds_test)}, device={device}")

    history = dict(epoch=[], train_loss=[], train_acc=[], val_loss=[], val_acc=[], val_auc=[], lr=[])
    best_val_loss = float("inf"); best_state = None; best_epoch = 0; pc = 0; early = False

    for epoch in range(1, EPOCHS + 1):
        tr_loss, tr_acc = train_one_epoch(model, ld_train, criterion, optimizer, device)
        val_loss, vy, vp, vpr = evaluate(model, ld_val, criterion, device)
        val_acc = accuracy_score(vy, vp)
        try:
            val_auc = roc_auc_score(vy, vpr)
        except ValueError:
            val_auc = float("nan")
        scheduler.step(val_loss)
        cur_lr = optimizer.param_groups[0]["lr"]
        for k, v in zip(("epoch", "train_loss", "train_acc", "val_loss", "val_acc", "val_auc", "lr"),
                        (epoch, tr_loss, tr_acc, val_loss, float(val_acc), float(val_auc), float(cur_lr))):
            history[k].append(v)
        print(f"     epoch {epoch:03d}: train_loss={tr_loss:.4f} val_loss={val_loss:.4f} "
              f"val_acc={val_acc:.4f} val_auc={val_auc:.4f}")
        if val_loss < best_val_loss:
            best_val_loss = val_loss; best_state = copy.deepcopy(model.state_dict())
            best_epoch = epoch; pc = 0
        else:
            pc += 1
            if pc >= PATIENCE:
                early = True; print(f"     early stopping at {epoch}, best={best_epoch}"); break

    if best_state is not None:
        model.load_state_dict(best_state)
    test_loss, ty, tp, tpr = evaluate(model, ld_test, criterion, device)
    metrics = compute_metrics(ty, tp, tpr); metrics["test_loss"] = float(test_loss)
    print(f"     TEST: ACC={metrics['accuracy']:.4f} F1={metrics['f1_score']:.4f} "
          f"MCC={metrics['mcc']:.4f} AUC={metrics['auc_roc']:.4f}")

    torch.save(model.state_dict(), os.path.join(out_dir, "model.pth"))
    pd.DataFrame(history).to_csv(os.path.join(out_dir, "history.csv"), index=False)
    with open(os.path.join(out_dir, "metrics.json"), "w") as f:
        json.dump(metrics, f, indent=2)

    pd.DataFrame(dict(
        global_cell_id=[c["global_cell_id"] for c in test_cells],
        slide=[c["slide"] for c in test_cells],
        cluster=[c["cluster"] for c in test_cells],
        label=ty, pred=tp, prob_tumor=tpr,
    )).to_csv(os.path.join(out_dir, "predictions.csv"), index=False)

    dname = disp(sname)
    save_training_history(history, os.path.join(out_dir, _to_filename(f"training_history_{dname}")))
    save_confusion_matrix(ty, tp, os.path.join(out_dir, _to_filename(f"confusion_matrix_{dname}")))

    return dict(image_set=sname, display_name=disp(sname), desc=cfg["desc"], fusion=fusion_tag,
                width=MODEL_WIDTH, in_channels=in_ch, total_params=n_params, seed=seed,
                train_size=len(train_cells), val_size=len(val_cells), test_size=len(test_cells),
                best_epoch=best_epoch, early_stopped=early, epochs_run=len(history["epoch"]), metrics=metrics)


# --------------------------- aggregate plots -------------------------
def _load_repeat_predictions(out_root, image_set):
    pairs = []
    for rd in sorted(_repeat_dirs(out_root)):
        pp = os.path.join(rd, image_set, "predictions.csv")
        if not os.path.isfile(pp):
            continue
        df = pd.read_csv(pp)
        y, p = df["label"].values, df["prob_tumor"].values
        if len(set(y)) < 2:
            continue
        pairs.append((y, p))
    return pairs


def _repeat_dirs(out_root):
    return [d for d in sorted(__import__("glob").glob(os.path.join(out_root, "repeat_*")))
            if os.path.isdir(d)]


def compute_mean_roc(out_root, image_set, n_pts=200):
    pairs = _load_repeat_predictions(out_root, image_set)
    if not pairs:
        return None
    grid = np.linspace(0, 1, n_pts); tprs = []; aucs = []
    for y, p in pairs:
        fpr, tpr, _ = roc_curve(y, p)
        it = np.interp(grid, fpr, tpr); it[0] = 0.0
        tprs.append(it); aucs.append(auc(fpr, tpr))
    tprs = np.vstack(tprs); mean_tpr = tprs.mean(0); mean_tpr[-1] = 1.0
    std_tpr = tprs.std(0, ddof=1) if tprs.shape[0] > 1 else np.zeros_like(mean_tpr)
    return dict(fpr_grid=grid, mean_tpr=mean_tpr, std_tpr=std_tpr,
                mean_auc=float(np.mean(aucs)),
                std_auc=float(np.std(aucs, ddof=1)) if len(aucs) > 1 else 0.0,
                n_repeats=len(aucs))


def save_mean_roc_plot(out_root, selected_sets, save_path):
    plt.figure(figsize=(7.5, 6.5)); any_plotted = False
    palette = sns.color_palette("tab10", len(selected_sets))
    for color, sname in zip(palette, selected_sets):
        res = compute_mean_roc(out_root, sname)
        if res is None:
            continue
        plt.plot(res["fpr_grid"], res["mean_tpr"], lw=2, color=color,
                 label=f"{disp(sname)}  AUC={res['mean_auc']:.3f}±{res['std_auc']:.3f} (N={res['n_repeats']})")
        plt.fill_between(res["fpr_grid"], np.clip(res["mean_tpr"] - res["std_tpr"], 0, 1),
                         np.clip(res["mean_tpr"] + res["std_tpr"], 0, 1), color=color, alpha=0.15)
        any_plotted = True
    if not any_plotted:
        plt.close(); return
    plt.plot([0, 1], [0, 1], "k--", lw=1, label="Chance")
    plt.xlim([0, 1]); plt.ylim([0, 1.02])
    plt.xlabel("False Positive Rate"); plt.ylabel("True Positive Rate")
    plt.legend(loc="lower right", fontsize=9); plt.grid(True, alpha=0.3)
    plt.tight_layout(); plt.savefig(save_path, dpi=180); plt.close()


def save_metrics_mean_bar(summary_df, save_path,
                          metrics=("accuracy", "precision", "recall", "f1_score", "auc_roc")):
    if summary_df.empty:
        return
    ordered = [s for s in SELECTED_SETS if s in summary_df["image_set"].unique()]
    n_sets, n_m = len(ordered), len(metrics)
    means = np.zeros((n_sets, n_m)); stds = np.zeros((n_sets, n_m))
    for i, s in enumerate(ordered):
        sub = summary_df[summary_df["image_set"] == s]
        for j, m in enumerate(metrics):
            if m in sub.columns:
                vals = sub[m].dropna().values
                if len(vals):
                    means[i, j] = float(np.mean(vals))
                    stds[i, j] = float(np.std(vals, ddof=1)) if len(vals) > 1 else 0.0
    x = np.arange(n_sets); bw = 0.82 / n_m
    plt.figure(figsize=(max(11, 2.4 * n_sets), 6.5)); ax = plt.gca()
    pal = sns.color_palette("Set2", n_m)
    for j, m in enumerate(metrics):
        off = (j - (n_m - 1) / 2) * bw
        bars = ax.bar(x + off, means[:, j], bw, yerr=stds[:, j], capsize=3,
                      label=m.replace("_", " ").title(), color=pal[j], edgecolor="black", linewidth=0.5)
        for r, v, sd in zip(bars, means[:, j], stds[:, j]):
            ax.text(r.get_x() + r.get_width() / 2, r.get_height() + sd + 0.012,
                    f"{v:.3f}", ha="center", va="bottom", fontsize=7.5)
    ax.set_xticks(x); ax.set_xticklabels([disp(s) for s in ordered], rotation=15, ha="right")
    ax.set_ylim(0, 1.18); ax.set_ylabel("Score (Mean ± Std)")
    ax.axhline(0.5, color="gray", ls=":", lw=1, alpha=0.6)
    ax.legend(title="Metric", loc="upper center", bbox_to_anchor=(0.5, -0.14), ncol=n_m, frameon=False)
    ax.grid(True, alpha=0.3, axis="y")
    plt.tight_layout(); plt.savefig(save_path, dpi=150, bbox_inches="tight"); plt.close()


def save_statistical_analysis(summary_df, save_path):
    if summary_df.empty:
        return
    metrics_test = ["accuracy", "precision", "recall", "f1_score", "auc_roc", "mcc",
                    "balanced_acc", "specificity"]
    present = [s for s in SELECTED_SETS if s in summary_df["image_set"].unique()]
    sheets = {}

    rows = []
    for s in present:
        sub = summary_df[summary_df["image_set"] == s]
        for m in metrics_test:
            if m not in sub.columns:
                continue
            vals = sub[m].dropna().values
            if not len(vals):
                continue
            mu = float(np.mean(vals)); sd = float(np.std(vals, ddof=1)) if len(vals) > 1 else 0.0
            se = sd / np.sqrt(len(vals)) if len(vals) > 1 else 0.0
            rows.append(dict(image_set=s, display_name=disp(s), metric=m, n=int(len(vals)),
                             mean=mu, std=sd, se=se, median=float(np.median(vals)),
                             min=float(np.min(vals)), max=float(np.max(vals)),
                             ci95_lower=mu - 1.96 * se, ci95_upper=mu + 1.96 * se))
    sheets["summary_stats"] = pd.DataFrame(rows)

    for m in metrics_test:
        if m not in summary_df.columns:
            continue
        wide = summary_df.pivot_table(index="repeat", columns="image_set", values=m, aggfunc="first")
        ordered = [s for s in present if s in wide.columns]; wide = wide[ordered]
        pairs = []
        for i, a in enumerate(ordered):
            for b in ordered[i + 1:]:
                paired = wide[[a, b]].dropna()
                if len(paired) < 2:
                    continue
                va, vb = paired[a].values, paired[b].values
                diff = va - vb; n = len(diff)
                md = float(np.mean(diff)); sdd = float(np.std(diff, ddof=1)) if n > 1 else 0.0
                sed = sdd / np.sqrt(n) if n > 1 else 0.0
                try:
                    t_stat, t_p = sstats.ttest_rel(va, vb)
                except Exception:
                    t_stat, t_p = np.nan, np.nan
                try:
                    w_stat, w_p = (np.nan, np.nan) if np.all(va == vb) else sstats.wilcoxon(va, vb)
                except Exception:
                    w_stat, w_p = np.nan, np.nan
                pairs.append(dict(metric=m, set_a=a, set_b=b, n_paired=int(n),
                                  mean_a=float(np.mean(va)), mean_b=float(np.mean(vb)),
                                  mean_diff_a_minus_b=md, std_diff=sdd,
                                  diff_ci95_lower=md - 1.96 * sed, diff_ci95_upper=md + 1.96 * sed,
                                  paired_t_pvalue=float(t_p), wilcoxon_pvalue=float(w_p),
                                  cohens_d_paired=float(md / sdd) if sdd > 0 else np.nan))
        if pairs:
            sheets[f"pairwise_{m}"[:31]] = pd.DataFrame(pairs)
        sheets[f"raw_{m}"[:31]] = wide.reset_index()

    try:
        with pd.ExcelWriter(save_path, engine="openpyxl") as w:
            for name, df in sheets.items():
                df.to_excel(w, sheet_name=name[:31], index=False)
        print(f"  Saved: {save_path}")
    except ModuleNotFoundError:
        base = os.path.splitext(save_path)[0]
        for name, df in sheets.items():
            df.to_csv(f"{base}_{name}.csv", index=False)
        print(f"  openpyxl missing; wrote CSVs at {base}_*.csv")


# --------------------------------- main ------------------------------
def main():
    ts = datetime.now().strftime("%Y%m%d_%H%M%S")
    out_root = os.path.join(OUTPUT_ROOT,
                            f"run_{ts}_weighted_split-{SPLIT_MODE}_sz{IMG_SIZE}_w{MODEL_WIDTH}_{VARIANT_FOLDER}")
    ensure_dir(out_root)

    print("=" * 80)
    print("CNN Cell Classification - Image Representation Comparison")
    print(f"Data root  : {DATA_ROOT}")
    print(f"Split mode : {SPLIT_MODE}   Repeats: {REPEATS}   Width: {MODEL_WIDTH}")
    print(f"Output     : {out_root}")
    print("=" * 80)

    set_seed(SEED)
    with open(os.path.join(out_root, "config.json"), "w") as f:
        json.dump(dict(timestamp=ts, data_root=DATA_ROOT, variant_folder=VARIANT_FOLDER,
                       selected_sets=SELECTED_SETS, display_names=DISPLAY_NAMES,
                       img_size=IMG_SIZE, batch_size=BATCH_SIZE, epochs=EPOCHS, lr=LR, wd=WD,
                       patience=PATIENCE, seed=SEED, repeats=REPEATS, model_width=MODEL_WIDTH,
                       train_ratio=TRAIN_R, val_ratio=VAL_R, test_ratio=TEST_R,
                       split_mode=SPLIT_MODE, output_dir=out_root), f, indent=2)

    print("\nDiscovering cells...")
    all_cells = discover_cells(DATA_ROOT)
    if not all_cells:
        raise SystemExit("No cells found. Check DATA_ROOT / folder structure.")
    required = collect_required_files(SELECTED_SETS, IMAGE_SETS)
    all_cells = filter_cells_with_files(all_cells, required)
    n0 = sum(1 for c in all_cells if c["label"] == 0)
    n1 = sum(1 for c in all_cells if c["label"] == 1)
    print(f"  Cells with all required files: {len(all_cells)} (N={n0}, T={n1})")
    if n0 == 0 or n1 == 0:
        raise SystemExit("Only one class present.")

    all_rows = []
    for rep in range(REPEATS):
        split_seed = SEED + rep * 1000
        print("\n" + "#" * 80 + f"\n# Repeat {rep + 1}/{REPEATS} (seed={split_seed}, split={SPLIT_MODE})")
        repeat_dir = os.path.join(out_root, f"repeat_{rep}"); ensure_dir(repeat_dir)
        try:
            train_cells, val_cells, test_cells = split_train_val_test(all_cells, split_seed, SPLIT_MODE)
        except Exception as e:
            print(f"  split failed: {e}"); traceback.print_exc(); continue
        print_split_summary("TRAIN", train_cells)
        print_split_summary("VAL", val_cells)
        print_split_summary("TEST", test_cells)
        if not has_two_classes(train_cells):
            print("  train has one class; skipping repeat."); continue

        for sname in SELECTED_SETS:
            cfg = IMAGE_SETS[sname]
            set_dir = os.path.join(repeat_dir, sname); ensure_dir(set_dir)
            try:
                res = train_image_set(sname, cfg, train_cells, val_cells, test_cells,
                                      set_dir, seed=split_seed + 123)
                if res is None:
                    continue
                row = dict(repeat=rep, image_set=res["image_set"], display_name=res["display_name"],
                           fusion=res["fusion"], width=res["width"], in_channels=res["in_channels"],
                           total_params=res["total_params"], train_size=res["train_size"],
                           val_size=res["val_size"], test_size=res["test_size"],
                           best_epoch=res["best_epoch"], early_stopped=res["early_stopped"],
                           epochs_run=res["epochs_run"], split_mode=SPLIT_MODE)
                row.update(res["metrics"])
                all_rows.append(row)
            except Exception as e:
                print(f"  error training {sname}: {e}"); traceback.print_exc()

    summary_df = pd.DataFrame(all_rows)
    if summary_df.empty:
        raise SystemExit("No successful runs.")
    summary_df.to_csv(os.path.join(out_root, "all_runs_summary.csv"), index=False)

    if REPEATS > 1:
        metric_cols = ["accuracy", "balanced_acc", "precision", "recall",
                       "specificity", "f1_score", "mcc", "auc_roc"]
        agg = []
        for s, sub in summary_df.groupby("image_set"):
            r = dict(image_set=s, display_name=disp(s), n_repeats=len(sub))
            for m in metric_cols:
                r[f"{m}_mean"] = float(sub[m].mean())
                r[f"{m}_std"] = float(sub[m].std(ddof=1)) if len(sub) > 1 else 0.0
            agg.append(r)
        pd.DataFrame(agg).to_csv(os.path.join(out_root, "aggregate_summary_mean_std.csv"), index=False)

    print("\nBuilding plots and statistics...")
    try:
        save_mean_roc_plot(out_root, SELECTED_SETS, os.path.join(out_root, "mean_roc_across_repeats.png"))
    except Exception as e:
        print(f"  ROC plot failed: {e}")
    try:
        save_metrics_mean_bar(summary_df, os.path.join(out_root, "mean_performance_metrics.png"))
    except Exception as e:
        print(f"  metrics bar failed: {e}")
    try:
        save_statistical_analysis(summary_df, os.path.join(out_root, "statistical_analysis.xlsx"))
    except Exception as e:
        print(f"  statistics failed: {e}")

    print(f"\nDone. Outputs in: {out_root}")


if __name__ == "__main__":
    main()