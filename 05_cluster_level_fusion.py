"""
05_cluster_level_fusion.py
==========================
Aggregate per-cell tumor probabilities (stage 04) up to the cluster level
(many cells -> one cluster decision) using the mean fusion rule, then report
cluster-level metrics, ROC curves and a paired comparison vs a 2D baseline.

INPUT : a stage-04 run folder containing config.json and repeat_*/<set>/predictions.csv
Requirements: numpy, pandas, scipy, scikit-learn, matplotlib, seaborn, openpyxl
"""

# ============================= USER CONFIG =============================
RUN_DIR = "path/to/cnn_output/run_..."      # a single stage-04 run folder
OUT_DIR = "path/to/cluster_fusion_output"
THRESHOLD = 0.5
TRIM = 0.1
PRIMARY_FUSION = "mean"
BASELINE_2D = "1_middle_layer"               # 2D set for paired Wilcoxon contrast
# ======================================================================

import os
import glob
import json
import datetime
import warnings
from collections import defaultdict

import numpy as np
import pandas as pd
from scipy import stats as scipy_stats
from sklearn.metrics import (
    accuracy_score, balanced_accuracy_score, precision_score, recall_score,
    f1_score, matthews_corrcoef, roc_auc_score, roc_curve, auc,
)

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import seaborn as sns

warnings.filterwarnings("ignore")

SELECTED_SETS = [
    "1_middle_layer", "2_xy_spaced_1",
    "3_triplanar_early", "3_triplanar_mid", "3_triplanar_late",
]
DISPLAY_NAMES = {
    "1_middle_layer": "Central XY Plane",
    "2_xy_spaced_1": "Adjacent XY Planes",
    "3_triplanar_early": "Tri-Planar Views (Early Fusion)",
    "3_triplanar_mid": "Tri-Planar Views (Mid Fusion)",
    "3_triplanar_late": "Tri-Planar Views (Late Fusion)",
}
SET_DIMENSION = {
    "1_middle_layer": "2D", "2_xy_spaced_1": "2D",
    "3_triplanar_early": "3D", "3_triplanar_mid": "3D", "3_triplanar_late": "3D",
}
FUSION_METHODS = ["mean"]
REQUIRED_COLS = ["global_cell_id", "slide", "cluster", "label", "pred", "prob_tumor"]
METRIC_COLS = ["accuracy", "balanced_acc", "precision", "recall",
               "specificity", "f1_score", "mcc", "auc_roc"]
sns.set_palette("colorblind")


def disp(name):
    return DISPLAY_NAMES.get(name, name.replace("_", " ").title())


def dim_of(name):
    return SET_DIMENSION.get(name, "?")


def ensure_dir(p):
    os.makedirs(p, exist_ok=True)


# ------------------------------ fusion -------------------------------
def _trimmed_mean(p, trim):
    p = np.asarray(p, dtype=float); n = p.size
    if n == 0:
        return float("nan")
    if n < 5 or trim <= 0:
        return float(np.mean(p))
    k = int(np.floor(n * trim))
    if k <= 0:
        return float(np.mean(p))
    core = np.sort(p)[k:n - k]
    return float(np.mean(core)) if core.size else float(np.mean(p))


def fuse_cluster(prob_cells, trim=0.1, threshold=0.5):
    p = np.asarray(prob_cells, dtype=float); p = p[~np.isnan(p)]
    if p.size == 0:
        return {m: float("nan") for m in FUSION_METHODS}
    return {"mean": float(np.mean(p))}


def fuse_predictions_df(df, repeat, image_set, trim=0.1, threshold=0.5):
    warns, rows = [], []
    for (slide, cluster), g in df.groupby(["slide", "cluster"], sort=True):
        probs = g["prob_tumor"].to_numpy(dtype=float)
        uniq = pd.unique(g["label"].dropna())
        if len(uniq) == 1:
            true_label = int(uniq[0])
        else:
            vals, counts = np.unique(g["label"].to_numpy(), return_counts=True)
            true_label = int(vals[np.argmax(counts)])
            warns.append(f"[r{repeat}|{image_set}] cluster '{cluster}' mixed labels; majority -> {true_label}")
        fused = fuse_cluster(probs, trim=trim, threshold=threshold)
        cell_frac = float(np.mean(g["pred"].to_numpy(dtype=float) >= 0.5))
        for m in FUSION_METHODS:
            score = fused[m]
            rows.append(dict(repeat=repeat, image_set=image_set, display_name=disp(image_set),
                             dimension=dim_of(image_set), slide=slide, cluster=cluster,
                             n_cells=int(len(g)), label=true_label, fusion_method=m, fused_score=score,
                             pred_at_threshold=int(score >= threshold) if not np.isnan(score) else -1,
                             cell_pred_tumor_frac=cell_frac))
    return rows, warns


# ------------------------------ metrics ------------------------------
def cluster_metrics(y_true, y_score, threshold=0.5):
    y_true = np.asarray(y_true, dtype=int); y_score = np.asarray(y_score, dtype=float)
    y_pred = (y_score >= threshold).astype(int)
    two_class = len(np.unique(y_true)) > 1
    n_normal = int((y_true == 0).sum()); n_tumor = int((y_true == 1).sum())
    m = dict(n_clusters=int(len(y_true)), n_normal=n_normal, n_tumor=n_tumor,
             accuracy=float(accuracy_score(y_true, y_pred)),
             balanced_acc=float(balanced_accuracy_score(y_true, y_pred)),
             precision=float(precision_score(y_true, y_pred, zero_division=0)),
             recall=float(recall_score(y_true, y_pred, zero_division=0)),
             specificity=float(((y_pred == 0) & (y_true == 0)).sum() / max(1, n_normal)),
             f1_score=float(f1_score(y_true, y_pred, zero_division=0)),
             mcc=float(matthews_corrcoef(y_true, y_pred)) if two_class else float("nan"))
    if two_class:
        try:
            m["auc_roc"] = float(roc_auc_score(y_true, y_score))
        except ValueError:
            m["auc_roc"] = float("nan")
    else:
        m["auc_roc"] = float("nan")
    return m


def cell_level_metrics(df, threshold=0.5):
    return cluster_metrics(df["label"].to_numpy(dtype=int),
                           df["prob_tumor"].to_numpy(dtype=float), threshold=threshold)


# ------------------------------ discovery ----------------------------
def discover_repeats(run_dir):
    reps = []
    for d in sorted(glob.glob(os.path.join(run_dir, "repeat_*"))):
        if not os.path.isdir(d):
            continue
        try:
            r = int(os.path.basename(d).split("_")[-1])
        except ValueError:
            r = len(reps)
        reps.append((r, d))
    return reps


def load_config(run_dir):
    p = os.path.join(run_dir, "config.json")
    if os.path.isfile(p):
        try:
            return json.load(open(p))
        except Exception:
            return {}
    return {}


def resolve_image_sets(run_dir, repeats, log):
    present = set()
    for _, rd in repeats:
        for sub in sorted(glob.glob(os.path.join(rd, "*"))):
            if os.path.isdir(sub) and os.path.isfile(os.path.join(sub, "predictions.csv")):
                present.add(os.path.basename(sub))
    missing = [s for s in SELECTED_SETS if s not in present]
    if missing:
        log(f"  WARNING: sets with no predictions.csv, skipped: {missing}")
    return [s for s in SELECTED_SETS if s in present]


# ------------------------------ pipeline -----------------------------
def run_pipeline(run_dir, threshold, trim):
    log_lines = []

    def log(msg):
        print(msg); log_lines.append(msg)

    log("=" * 80 + "\nCLUSTER-LEVEL PROBABILITY FUSION")
    log(f"Run dir: {run_dir}\nThreshold: {threshold}  Trim: {trim}")
    cfg = load_config(run_dir)
    if cfg:
        log(f"  config: split_mode={cfg.get('split_mode')}, repeats={cfg.get('repeats')}")

    repeats = discover_repeats(run_dir)
    if not repeats:
        raise SystemExit(f"No repeat_* under {run_dir}")
    log(f"Found {len(repeats)} repeat folder(s).")
    image_sets = resolve_image_sets(run_dir, repeats, log)
    if not image_sets:
        raise SystemExit("No SELECTED_SETS have predictions.csv.")
    log(f"Processing image sets: {image_sets}")

    all_cluster_rows, per_repeat_rows, cell_level_rows, all_warns = [], [], [], []
    skipped_auc = defaultdict(int)

    for r, rd in repeats:
        for sname in image_sets:
            pp = os.path.join(rd, sname, "predictions.csv")
            if not os.path.isfile(pp):
                continue
            df = pd.read_csv(pp)
            missing = [c for c in REQUIRED_COLS if c not in df.columns]
            if missing:
                raise SystemExit(f"{pp} missing columns {missing}")
            if len(df) == 0:
                continue
            cell_level_rows.append(dict(repeat=r, image_set=sname, display_name=disp(sname),
                                        dimension=dim_of(sname), level="cell",
                                        **cell_level_metrics(df, threshold)))
            rows, warns = fuse_predictions_df(df, r, sname, trim=trim, threshold=threshold)
            all_cluster_rows.extend(rows); all_warns.extend(warns)
            cl_df = pd.DataFrame(rows)
            for m in FUSION_METHODS:
                sub = cl_df[cl_df["fusion_method"] == m]
                met = cluster_metrics(sub["label"].to_numpy(), sub["fused_score"].to_numpy(), threshold)
                if np.isnan(met["auc_roc"]):
                    skipped_auc[(sname, m)] += 1
                per_repeat_rows.append(dict(repeat=r, image_set=sname, display_name=disp(sname),
                                            dimension=dim_of(sname), fusion_method=m, **met))

    per_cluster_df = pd.DataFrame(all_cluster_rows)
    per_repeat_df = pd.DataFrame(per_repeat_rows)
    cell_df = pd.DataFrame(cell_level_rows)
    if per_repeat_df.empty:
        raise SystemExit("No cluster metrics produced.")
    return per_cluster_df, per_repeat_df, cell_df, image_sets, skipped_auc, all_warns, log, log_lines


def aggregate_metrics(per_repeat_df, image_sets, skipped_auc):
    rows = []
    for sname in image_sets:
        for m in FUSION_METHODS:
            sub = per_repeat_df[(per_repeat_df["image_set"] == sname) &
                                (per_repeat_df["fusion_method"] == m)]
            if sub.empty:
                continue
            row = dict(image_set=sname, display_name=disp(sname), dimension=dim_of(sname),
                       fusion_method=m, n_repeats=int(len(sub)),
                       n_repeats_skipped_for_auc=int(skipped_auc.get((sname, m), 0)),
                       mean_test_clusters=float(sub["n_clusters"].mean()))
            for met in METRIC_COLS:
                vals = sub[met].to_numpy(dtype=float); vals = vals[~np.isnan(vals)]
                row[f"{met}_mean"] = float(np.mean(vals)) if vals.size else float("nan")
                row[f"{met}_std"] = float(np.std(vals, ddof=1)) if vals.size > 1 else 0.0
            rows.append(row)
    return pd.DataFrame(rows)


def build_cell_vs_cluster(cell_df, per_repeat_df, primary_fusion, image_sets):
    rows = []
    metrics = ["accuracy", "balanced_acc", "f1_score", "mcc", "auc_roc"]
    for sname in image_sets:
        cell_sub = cell_df[cell_df["image_set"] == sname]
        clus_sub = per_repeat_df[(per_repeat_df["image_set"] == sname) &
                                 (per_repeat_df["fusion_method"] == primary_fusion)]
        if cell_sub.empty or clus_sub.empty:
            continue
        row = dict(image_set=sname, display_name=disp(sname), dimension=dim_of(sname),
                   primary_fusion=primary_fusion)
        for met in metrics:
            cv = cell_sub[met].to_numpy(dtype=float); cv = cv[~np.isnan(cv)]
            kv = clus_sub[met].to_numpy(dtype=float); kv = kv[~np.isnan(kv)]
            cm = float(np.mean(cv)) if cv.size else float("nan")
            km = float(np.mean(kv)) if kv.size else float("nan")
            row[f"cell_{met}"] = cm; row[f"cluster_{met}"] = km; row[f"delta_{met}"] = km - cm
        rows.append(row)
    return pd.DataFrame(rows)


def paired_wilcoxon_vs_baseline(per_repeat_df, primary_fusion, baseline_2d, image_sets, log):
    if baseline_2d not in image_sets:
        log(f"  (skip paired test: baseline '{baseline_2d}' not present)")
        return pd.DataFrame()
    base = per_repeat_df[(per_repeat_df["image_set"] == baseline_2d) &
                         (per_repeat_df["fusion_method"] == primary_fusion)].set_index("repeat")["auc_roc"]
    rows = []
    for sname in image_sets:
        if sname == baseline_2d:
            continue
        cur = per_repeat_df[(per_repeat_df["image_set"] == sname) &
                            (per_repeat_df["fusion_method"] == primary_fusion)].set_index("repeat")["auc_roc"]
        joined = pd.concat([base.rename("base"), cur.rename("cur")], axis=1).dropna()
        n = len(joined)
        if n < 3 or np.allclose(joined["base"].values, joined["cur"].values):
            stat, p = float("nan"), float("nan")
        else:
            try:
                stat, p = scipy_stats.wilcoxon(joined["cur"].values, joined["base"].values)
            except ValueError:
                stat, p = float("nan"), float("nan")
        rows.append(dict(image_set=sname, display_name=disp(sname), dimension=dim_of(sname),
                         baseline=baseline_2d, fusion=primary_fusion, n_paired_repeats=n,
                         mean_auc_set=float(joined["cur"].mean()) if n else float("nan"),
                         mean_auc_baseline=float(joined["base"].mean()) if n else float("nan"),
                         mean_auc_delta=float((joined["cur"] - joined["base"]).mean()) if n else float("nan"),
                         wilcoxon_stat=float(stat), wilcoxon_p=float(p)))
    return pd.DataFrame(rows)


def mean_roc_across_repeats(per_cluster_df, image_set, fusion, n_grid=200):
    sub = per_cluster_df[(per_cluster_df["image_set"] == image_set) &
                         (per_cluster_df["fusion_method"] == fusion)].dropna(subset=["fused_score", "label"])
    if sub.empty:
        return None
    grid = np.linspace(0, 1, n_grid); tprs = []; aucs = []
    for _, g in sub.groupby("repeat"):
        y = g["label"].to_numpy(dtype=int); s = g["fused_score"].to_numpy(dtype=float)
        if len(np.unique(y)) < 2:
            continue
        fpr, tpr, _ = roc_curve(y, s)
        it = np.interp(grid, fpr, tpr); it[0] = 0.0
        tprs.append(it); aucs.append(float(auc(fpr, tpr)))
    if not tprs:
        return None
    mean_tpr = np.mean(tprs, axis=0); mean_tpr[-1] = 1.0
    return dict(grid=grid, mean_tpr=mean_tpr, std_tpr=np.std(tprs, axis=0),
                mean_auc=float(np.mean(aucs)),
                std_auc=float(np.std(aucs, ddof=1)) if len(aucs) > 1 else 0.0, n_repeats=len(aucs))


def fig_mean_roc(per_cluster_df, image_sets, primary_fusion, out_base):
    fig = plt.figure(figsize=(7.5, 6.5))
    pal = sns.color_palette("colorblind", len(image_sets))
    cmap = {s: pal[i] for i, s in enumerate(image_sets)}
    any_plotted = False
    for sname in image_sets:
        res = mean_roc_across_repeats(per_cluster_df, sname, primary_fusion)
        if res is None:
            continue
        ls = "-" if dim_of(sname) == "3D" else "--"
        plt.plot(res["grid"], res["mean_tpr"], lw=2, ls=ls, color=cmap[sname],
                 label=f"[{dim_of(sname)}] {disp(sname)} AUC={res['mean_auc']:.3f}±{res['std_auc']:.3f}")
        plt.fill_between(res["grid"], np.clip(res["mean_tpr"] - res["std_tpr"], 0, 1),
                         np.clip(res["mean_tpr"] + res["std_tpr"], 0, 1), color=cmap[sname], alpha=0.10)
        any_plotted = True
    if not any_plotted:
        plt.close(fig); return
    plt.plot([0, 1], [0, 1], "k:", lw=1, label="Chance")
    plt.xlim([0, 1]); plt.ylim([0, 1.02])
    plt.xlabel("False Positive Rate"); plt.ylabel("True Positive Rate")
    plt.title("Mean cluster-level ROC across repeats", fontsize=10)
    plt.legend(loc="lower right", fontsize=8); plt.grid(True, alpha=0.3)
    fig.savefig(out_base + ".png", dpi=180, bbox_inches="tight"); plt.close(fig)


def fig_metrics_bar(agg_df, primary_fusion, out_base,
                    metrics=("accuracy", "f1_score", "mcc", "auc_roc")):
    sub = agg_df[agg_df["fusion_method"] == primary_fusion]
    sub = sub.set_index("image_set").reindex([s for s in SELECTED_SETS if s in sub["image_set"].values]).dropna(how="all")
    if sub.empty:
        return
    x = np.arange(len(sub)); n_m = len(metrics); bw = 0.8 / n_m
    pal = sns.color_palette("Set2", n_m)
    fig = plt.figure(figsize=(max(11, 2.4 * len(sub)), 6.5)); ax = plt.gca()
    for j, m in enumerate(metrics):
        means = sub[f"{m}_mean"].to_numpy(dtype=float); stds = sub[f"{m}_std"].to_numpy(dtype=float)
        off = (j - (n_m - 1) / 2) * bw
        bars = ax.bar(x + off, means, bw, yerr=stds, capsize=3, label=m, color=pal[j],
                      edgecolor="black", linewidth=0.5)
        for r, v, sd in zip(bars, means, stds):
            if not np.isnan(v):
                ax.text(r.get_x() + r.get_width() / 2, r.get_height() + (0 if np.isnan(sd) else sd) + 0.012,
                        f"{v:.3f}", ha="center", va="bottom", fontsize=7.5)
    ax.set_xticks(x); ax.set_xticklabels([f"[{dim_of(s)}]\n{disp(s)}" for s in sub.index], rotation=12, ha="center")
    ax.set_ylim(0, 1.18); ax.set_ylabel("Score (mean ± std)")
    ax.set_title(f"Cluster-level performance (fusion = {primary_fusion})")
    ax.axhline(0.5, color="gray", ls=":", lw=1, alpha=0.6)
    ax.legend(title="Metric", loc="upper center", bbox_to_anchor=(0.5, -0.10), ncol=n_m, frameon=False)
    ax.grid(True, alpha=0.3, axis="y")
    fig.savefig(out_base + ".png", dpi=180, bbox_inches="tight"); plt.close(fig)


def export_excel(save_path, per_cluster_df, per_repeat_df, agg_df, cvc_df, wilcoxon_df, log):
    try:
        with pd.ExcelWriter(save_path, engine="openpyxl") as w:
            per_cluster_df.to_excel(w, sheet_name="per_cluster", index=False)
            per_repeat_df.to_excel(w, sheet_name="per_repeat", index=False)
            agg_df.to_excel(w, sheet_name="aggregate", index=False)
            cvc_df.to_excel(w, sheet_name="cell_vs_cluster", index=False)
            if not wilcoxon_df.empty:
                wilcoxon_df.to_excel(w, sheet_name="wilcoxon_vs_2d", index=False)
        log(f"  Saved: {os.path.basename(save_path)}")
    except ModuleNotFoundError:
        base = os.path.splitext(save_path)[0]
        per_cluster_df.to_csv(f"{base}__per_cluster.csv", index=False)
        per_repeat_df.to_csv(f"{base}__per_repeat.csv", index=False)
        agg_df.to_csv(f"{base}__aggregate.csv", index=False)
        cvc_df.to_csv(f"{base}__cell_vs_cluster.csv", index=False)
        log(f"  openpyxl missing; wrote CSVs at {base}__*.csv")


def run(run_dir=RUN_DIR, out_dir=OUT_DIR, threshold=THRESHOLD, trim=TRIM,
        primary_fusion=PRIMARY_FUSION, baseline_2d=BASELINE_2D):
    run_dir = os.path.abspath(run_dir)
    if not os.path.isdir(run_dir):
        raise SystemExit(f"RUN_DIR does not exist: {run_dir}")

    today = datetime.date.today().strftime("%Y%m%d")
    base_out = out_dir or os.path.join(run_dir, "cluster_fusion")
    out_dir = os.path.join(base_out, f"rerun_{today}")
    if os.path.isdir(out_dir):
        k = 2
        while os.path.isdir(f"{out_dir}_v{k}"):
            k += 1
        out_dir = f"{out_dir}_v{k}"
    ensure_dir(out_dir)

    (per_cluster_df, per_repeat_df, cell_df, image_sets,
     skipped_auc, all_warns, log, log_lines) = run_pipeline(run_dir, threshold, trim)

    agg_df = aggregate_metrics(per_repeat_df, image_sets, skipped_auc)
    cvc_df = build_cell_vs_cluster(cell_df, per_repeat_df, primary_fusion, image_sets)
    wilcoxon_df = paired_wilcoxon_vs_baseline(per_repeat_df, primary_fusion, baseline_2d, image_sets, log)

    per_cluster_df.to_csv(os.path.join(out_dir, "cluster_fusion_per_cluster.csv"), index=False)
    per_repeat_df.to_csv(os.path.join(out_dir, "cluster_metrics_per_repeat.csv"), index=False)
    agg_df.to_csv(os.path.join(out_dir, "cluster_metrics_aggregate.csv"), index=False)
    cvc_df.to_csv(os.path.join(out_dir, "cell_vs_cluster_comparison.csv"), index=False)
    if not wilcoxon_df.empty:
        wilcoxon_df.to_csv(os.path.join(out_dir, "wilcoxon_vs_2d_baseline.csv"), index=False)

    export_excel(os.path.join(out_dir, "cluster_fusion_results.xlsx"),
                 per_cluster_df, per_repeat_df, agg_df, cvc_df, wilcoxon_df, log)

    fig_mean_roc(per_cluster_df, image_sets, primary_fusion,
                 os.path.join(out_dir, f"cluster_roc_overlay_MEAN_{primary_fusion}"))
    fig_metrics_bar(agg_df, primary_fusion, os.path.join(out_dir, f"cluster_metrics_bar_{primary_fusion}"))

    log("\n" + "=" * 80 + f"\nCLUSTER-LEVEL SUMMARY (fusion={primary_fusion}, threshold={threshold})")
    head = agg_df[agg_df["fusion_method"] == primary_fusion].sort_values("auc_roc_mean", ascending=False)
    with pd.option_context("display.float_format", "{:.4f}".format, "display.max_columns", None, "display.width", 200):
        cols = [c for c in ["display_name", "dimension", "n_repeats", "auc_roc_mean", "auc_roc_std",
                            "accuracy_mean", "f1_score_mean", "mcc_mean"] if c in head.columns]
        log(head[cols].to_string(index=False))

    if all_warns:
        log(f"\nWARNINGS ({len(all_warns)}):")
        for wln in all_warns[:20]:
            log(f"  {wln}")

    with open(os.path.join(out_dir, "cluster_fusion_summary.txt"), "w") as f:
        f.write("\n".join(log_lines) + "\n")
    log(f"\nDone. Outputs in: {out_dir}")
    return dict(per_cluster=per_cluster_df, per_repeat=per_repeat_df, aggregate=agg_df,
                cell_vs_cluster=cvc_df, wilcoxon=wilcoxon_df, out_dir=out_dir)


if __name__ == "__main__":
    run()