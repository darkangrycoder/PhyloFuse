"""
evaluate.py
===========
Post-training evaluation and reporting:
  - loads the best checkpoint
  - runs inference on val and (genuinely held-out) test
  - prints/saves the metrics table for every taxonomy level
  - geo error (Haversine km) + SRP in-range accuracy
  - training-curve plots, confusion matrices, ROC curves
  - best/worst-20 performing classes per level

Usage:
    python evaluate.py                       # uses checkpoints in CKPT_DIR
    python evaluate.py --ckpt-dir ./checkpoints --out-dir ./eval_out
"""
import argparse
import json
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F
from sklearn.metrics import (confusion_matrix, precision_recall_fscore_support,
                              roc_auc_score, roc_curve, auc as sk_auc)
from sklearn.preprocessing import label_binarize
from tqdm.auto import tqdm

from checkpoint import CheckpointManager
from config import AUTOCAST_DTYPE, CKPT_DIR, DEVICE, N_LEVELS, TAX_LEVELS
from data_load import load_bundle
from metrics import compute_metrics, print_metrics_table
from model import build_model
from preprocess import GeoCellizer, build_dataloaders, build_geo_prior_tensors, DataLoaders
from train_utils import haversine_km_torch


def load_best_checkpoint(ckpt_dir, mirror_dir, model, proto_bank, ema_teacher, device):
    ckpt_mgr = CheckpointManager(ckpt_dir, mirror_dir, device=device)
    best_path = Path(ckpt_dir) / "best.pt"
    if not best_path.exists() and mirror_dir:
        best_path = Path(mirror_dir) / "best.pt"
    ckpt = torch.load(best_path, map_location=device, weights_only=False)
    ema_teacher.shadow = ckpt["ema_shadow"]
    ema_teacher.apply_to(model)
    proto_bank.load_state_dict(ckpt["proto_bank"])
    model.eval()
    print(f"Loaded best checkpoint: epoch {ckpt['epoch']}  val-sp={ckpt['best_val_sp']:.2f}%")
    return ckpt


@torch.no_grad()
def run_inference(model, loader, cellizer, geo_prior, device):
    """Runs the model over a loader, returning per-level preds/true/scores
    plus geo error (km) and SRP in-range flags."""
    all_preds = {i: [] for i in range(N_LEVELS)}
    all_true = {i: [] for i in range(N_LEVELS)}
    all_scores = {i: [] for i in range(N_LEVELS)}
    geo_km, in_range = [], []

    for imgs, tax, geo_t in tqdm(loader, ncols=90):
        imgs = imgs.to(device).to(memory_format=torch.channels_last)
        tax = tax.to(device)
        geo_t = {k: v.to(device) for k, v in geo_t.items()}
        with torch.autocast(device_type="cuda", dtype=AUTOCAST_DTYPE, enabled=torch.cuda.is_available()):
            out = model(imgs)
        for i in range(N_LEVELS):
            all_preds[i].extend(out["logits_list"][i].argmax(1).cpu().tolist())
            all_true[i].extend(tax[:, i].cpu().tolist())
            all_scores[i].append(F.softmax(out["logits_list"][i].float(), dim=1).cpu().numpy())

        cl_f, res_f = out["geo_refined"]
        bc = cl_f.argmax(1)
        for b in range(imgs.size(0)):
            if geo_t["valid"][b] < 0.5:
                continue
            ci = bc[b].item()
            clat, clon = cellizer.cell_center(ci)
            plat_raw = clat + res_f[b, 0].item() * 5.0
            plon_raw = clon + res_f[b, 1].item() * 10.0
            psp = out["logits_list"][6][b].argmax().item()
            plat, plon, _ = geo_prior.refine(psp, plat_raw, plon_raw)
            km = haversine_km_torch(torch.tensor([plat]), torch.tensor([plon]),
                                     torch.tensor([geo_t["lat"][b].item()]),
                                     torch.tensor([geo_t["lon"][b].item()])).item()
            geo_km.append(km)
            in_range.append(geo_prior.in_range(psp, plat, plon, multiplier=2.0))

    all_scores = {i: np.vstack(v) for i, v in all_scores.items()}
    return all_true, all_preds, all_scores, geo_km, in_range


def level_rows(all_true, all_preds, all_scores):
    return [compute_metrics(all_true[i], all_preds[i],
                             TAX_LEVELS[i] if TAX_LEVELS[i] != "name" else "species",
                             y_scores=all_scores[i]) for i in range(N_LEVELS)]


def report_geo(geo_km, in_range, label):
    if not geo_km:
        return {}
    arr = np.array(geo_km)
    print(f"\n  Geo (Haversine, {len(arr):,} {label} samples with GPS):")
    print(f"    Mean                : {arr.mean():.1f} km")
    print(f"    Median              : {np.median(arr):.1f} km")
    print(f"    In-range (2x radius): {np.mean(in_range)*100:.1f}%  <- SRP accuracy")
    for r in (100, 500, 1000, 2500):
        print(f"    < {r:>4} km            : {(arr < r).mean()*100:.1f}%")
    return {"mean_km": float(arr.mean()), "median_km": float(np.median(arr)),
            "in_range_pct": float(np.mean(in_range) * 100)}


def plot_training_curves(history, out_dir: Path):
    hist_df = pd.DataFrame(history)
    if hist_df.empty:
        print("  No training history found — skipping training curve plot.")
        return
    fig, axes = plt.subplots(3, 4, figsize=(22, 13))

    axes[0, 0].plot(hist_df["epoch"], hist_df["tr_sp"], label="Train")
    axes[0, 0].plot(hist_df["epoch"], hist_df["v_name"], label="Val species")
    axes[0, 0].set_title("Species Top-1"); axes[0, 0].legend(); axes[0, 0].grid(True)

    axes[0, 1].plot(hist_df["epoch"], hist_df["v_kingdom"], label="Kingdom")
    axes[0, 1].plot(hist_df["epoch"], hist_df["v_phylum"], label="Phylum")
    axes[0, 1].plot(hist_df["epoch"], hist_df["v_class"], label="Class")
    axes[0, 1].set_title("Coarse Taxonomy"); axes[0, 1].legend(); axes[0, 1].grid(True)

    axes[0, 2].plot(hist_df["epoch"], hist_df["geo_median_km"])
    axes[0, 2].set_title("Geo Median Error (km)"); axes[0, 2].grid(True)

    if "in_range_pct" in hist_df.columns:
        axes[0, 3].plot(hist_df["epoch"], hist_df["in_range_pct"], color="green")
        axes[0, 3].set_title("SRP Range Accuracy (2x radius %)"); axes[0, 3].grid(True)

    axes[1, 0].plot(hist_df["epoch"], hist_df["loss"])
    axes[1, 0].set_title("Total Loss"); axes[1, 0].grid(True)

    if "tpcl" in hist_df.columns:
        axes[1, 1].plot(hist_df["epoch"], hist_df["tpcl"], label="TPCL")
        axes[1, 1].plot(hist_df["epoch"], hist_df.get("srp", [0] * len(hist_df)), label="SRP")
        axes[1, 1].set_title("TPCL & SRP Loss"); axes[1, 1].legend(); axes[1, 1].grid(True)

    if "f1_mac" in hist_df.columns:
        axes[1, 2].plot(hist_df["epoch"], hist_df["f1_mac"], label="F1-macro")
        axes[1, 2].set_title("Species F1-macro"); axes[1, 2].legend(); axes[1, 2].grid(True)

    axes[1, 3].plot(hist_df["epoch"], hist_df["cw"], label="tpcl/pi weight")
    if "srp_w" in hist_df.columns:
        axes[1, 3].plot(hist_df["epoch"], hist_df["srp_w"], label="srp weight")
    axes[1, 3].set_title("Curriculum Weights"); axes[1, 3].legend(); axes[1, 3].grid(True)

    new_cols = [f"v_{lvl}" for lvl in TAX_LEVELS[7:] if f"v_{lvl}" in hist_df.columns]
    for c in new_cols:
        axes[2, 0].plot(hist_df["epoch"], hist_df[c], label=c.replace("v_", ""))
    axes[2, 0].set_title("New Levels (supercategory/common_name/specific_epithet)")
    axes[2, 0].legend(); axes[2, 0].grid(True)

    axes[2, 1].plot(hist_df["epoch"], hist_df["v_family"], label="Family")
    axes[2, 1].plot(hist_df["epoch"], hist_df["v_genus"], label="Genus")
    axes[2, 1].plot(hist_df["epoch"], hist_df["v_order"], label="Order")
    axes[2, 1].set_title("Mid Taxonomy"); axes[2, 1].legend(); axes[2, 1].grid(True)

    if "lr" in hist_df.columns:
        axes[2, 2].plot(hist_df["epoch"], hist_df["lr"])
        axes[2, 2].set_title("Learning Rate"); axes[2, 2].grid(True)

    if "top1" in hist_df.columns:
        axes[2, 3].plot(hist_df["epoch"], hist_df["top1"], label="Species top-1")
    axes[2, 3].set_title("Species Top-1 (eval metric)"); axes[2, 3].legend(); axes[2, 3].grid(True)

    plt.suptitle("PhyloFuse Training Curves", fontsize=14, fontweight="bold")
    plt.tight_layout()
    fpath = out_dir / "training_curves.png"
    plt.savefig(fpath); plt.close(fig)
    print(f"Saved {fpath}")


def plot_confusion_matrices(all_true_t, all_preds_t, encoders, species_enc, cat_lookup,
                             n_classes_per_level, out_dir: Path, max_classes=25):
    cm_dir = out_dir / "confusion_matrices"
    cm_dir.mkdir(exist_ok=True, parents=True)

    inv_species = {i: cat_lookup[cid]["name"] for cid, i in species_enc.items()}
    inv_encoders = {lvl: {i: v for v, i in enc.items()} for lvl, enc in encoders.items()}

    def _label_for(lvl_name, idx):
        if lvl_name == "name":
            return inv_species.get(idx, str(idx))
        return str(inv_encoders.get(lvl_name, {}).get(idx, idx))

    for i, lvl_name in enumerate(TAX_LEVELS):
        lvl_label = lvl_name if lvl_name != "name" else "species"
        y_true, y_pred = np.array(all_true_t[i]), np.array(all_preds_t[i])
        n_cls = n_classes_per_level[i]

        if n_cls > max_classes:
            top_classes = pd.Series(y_true).value_counts().head(max_classes).index.tolist()
            mask = np.isin(y_true, top_classes)
            yt, yp, labels = y_true[mask], y_pred[mask], top_classes
            title_suffix = f" (top {max_classes} most frequent of {n_cls})"
        else:
            yt, yp, labels = y_true, y_pred, list(range(n_cls))
            title_suffix = ""

        if len(yt) == 0:
            continue
        cm = confusion_matrix(yt, yp, labels=labels, normalize="true")
        label_names = [_label_for(lvl_name, l) for l in labels]
        n = len(labels)
        fig, ax = plt.subplots(figsize=(max(7, n * 0.55), max(6, n * 0.5)))
        im = ax.imshow(cm, cmap="Blues", vmin=0, vmax=1)
        ax.set_title(f"Confusion Matrix — {lvl_label}{title_suffix} (Test, row-normalized)")
        ax.set_xlabel("Predicted"); ax.set_ylabel("True")
        ax.set_xticks(range(n)); ax.set_yticks(range(n))
        fs_tick = 7 if n > 10 else 9
        ax.set_xticklabels(label_names, rotation=90, fontsize=fs_tick)
        ax.set_yticklabels(label_names, fontsize=fs_tick)
        fs_cell = 7 if n > 15 else (8 if n > 10 else 9)
        for r in range(n):
            for c in range(n):
                v = cm[r, c]
                if v < 0.005 and n > 10:
                    continue
                ax.text(c, r, f"{v*100:.0f}", ha="center", va="center",
                         color=("white" if v > 0.5 else "black"), fontsize=fs_cell)
        plt.colorbar(im, ax=ax, fraction=0.046, pad=0.04)
        plt.tight_layout()
        plt.savefig(cm_dir / f"confmat_{lvl_label}.png", dpi=120)
        plt.close(fig)
    print(f"Saved confusion matrices to {cm_dir}")


def plot_roc_curves(all_true_t, all_scores_t, n_classes_per_level, out_dir: Path):
    roc_dir = out_dir / "roc_curves"
    roc_dir.mkdir(exist_ok=True, parents=True)
    fig, axes = plt.subplots(2, 5, figsize=(24, 9))
    axes = axes.flatten()

    for i, lvl_name in enumerate(TAX_LEVELS):
        lvl_label = lvl_name if lvl_name != "name" else "species"
        ax = axes[i]
        y_true = np.array(all_true_t[i])
        scores = all_scores_t[i]
        n_cls = n_classes_per_level[i]
        try:
            y_bin = label_binarize(y_true, classes=list(range(n_cls)))
            if n_cls == 2:
                y_bin = np.hstack([1 - y_bin, y_bin])
            fpr, tpr, _ = roc_curve(y_bin.ravel(), scores.ravel())
            roc_auc = sk_auc(fpr, tpr)
            ax.plot(fpr, tpr, label=f"micro-avg AUC={roc_auc:.3f}", color="#C44E52")
            ax.plot([0, 1], [0, 1], "k--", lw=0.8)
            ax.set_title(lvl_label); ax.legend(fontsize=8); ax.grid(True)
        except Exception as e:
            ax.set_title(f"{lvl_label} (ROC unavailable)")
            print(f"  ROC skipped for {lvl_label}: {e}")

    plt.suptitle("ROC Curves — Micro-average One-vs-Rest, Test set", fontsize=14, fontweight="bold")
    plt.tight_layout()
    fpath = roc_dir / "roc_all_levels.png"
    plt.savefig(fpath, dpi=120); plt.close(fig)
    print(f"Saved combined ROC image: {fpath}")


def best_worst_classes(all_true_t, all_preds_t, all_scores_t, encoders, species_enc, cat_lookup,
                        n_classes_per_level, out_dir: Path, min_samples=3, top_n=20, primary="f1"):
    bw_dir = out_dir / "best_worst_classes"
    bw_dir.mkdir(exist_ok=True, parents=True)

    inv_species = {i: cat_lookup[cid]["name"] for cid, i in species_enc.items()}
    inv_encoders = {lvl: {i: v for v, i in enc.items()} for lvl, enc in encoders.items()}

    def _label_for(lvl_name, idx):
        if lvl_name == "name":
            return inv_species.get(idx, str(idx))
        return str(inv_encoders.get(lvl_name, {}).get(idx, idx))

    all_level_dfs = []
    for i, lvl_name in enumerate(TAX_LEVELS):
        lvl_label = lvl_name if lvl_name != "name" else "species"
        y_true = np.array(all_true_t[i]); y_pred = np.array(all_preds_t[i])
        scores = all_scores_t[i]
        n_cls = n_classes_per_level[i]
        labels_all = list(range(n_cls))

        p, r, f1, s = precision_recall_fscore_support(y_true, y_pred, labels=labels_all,
                                                        average=None, zero_division=0)
        top3 = np.full(n_cls, np.nan); top5 = np.full(n_cls, np.nan)
        if n_cls > 3:
            hits3 = (np.argsort(-scores, axis=1)[:, :3] == y_true[:, None]).any(axis=1)
            for c in range(n_cls):
                m = y_true == c
                if m.sum() > 0:
                    top3[c] = hits3[m].mean() * 100
        if n_cls > 5:
            hits5 = (np.argsort(-scores, axis=1)[:, :5] == y_true[:, None]).any(axis=1)
            for c in range(n_cls):
                m = y_true == c
                if m.sum() > 0:
                    top5[c] = hits5[m].mean() * 100

        auc = np.full(n_cls, np.nan)
        for c in range(n_cls):
            y_bin = (y_true == c).astype(int)
            if 0 < y_bin.sum() < len(y_bin):
                try:
                    auc[c] = roc_auc_score(y_bin, scores[:, c]) * 100
                except Exception:
                    pass

        df = pd.DataFrame({"level": lvl_label, "class_idx": labels_all,
                            "label": [_label_for(lvl_name, c) for c in labels_all],
                            "n_samples": s, "top1_acc": r * 100, "top3_acc": top3, "top5_acc": top5,
                            "precision": p * 100, "recall": r * 100, "f1": f1 * 100, "auc": auc})
        df = df[df["n_samples"] >= min_samples].reset_index(drop=True)
        all_level_dfs.append(df)
        if df.empty:
            continue

        df_sorted = df.sort_values([primary, "n_samples"], ascending=[False, False]).reset_index(drop=True)
        n_elig = len(df_sorted)
        k = min(top_n, max(1, n_elig // 2)) if n_elig > top_n else n_elig
        best = df_sorted.head(k)
        worst = df_sorted.tail(k).iloc[::-1] if n_elig > top_n else df_sorted.iloc[::-1]

        fig, axes = plt.subplots(1, 2, figsize=(16, max(6, k * 0.35)))
        b = best.iloc[::-1]
        axes[0].barh(range(len(b)), b[primary], color="#4C956C")
        axes[0].set_yticks(range(len(b)))
        axes[0].set_yticklabels([f"{l} (n={n})" for l, n in zip(b["label"], b["n_samples"])], fontsize=8)
        axes[0].set_xlim(0, 100); axes[0].set_title(f"Top {k} Best — {lvl_label}")
        w = worst.iloc[::-1]
        axes[1].barh(range(len(w)), w[primary], color="#C1443C")
        axes[1].set_yticks(range(len(w)))
        axes[1].set_yticklabels([f"{l} (n={n})" for l, n in zip(w["label"], w["n_samples"])], fontsize=8)
        axes[1].set_xlim(0, 100); axes[1].set_title(f"Top {k} Worst — {lvl_label}")
        plt.tight_layout()
        plt.savefig(bw_dir / f"best_worst_{lvl_label}.png", dpi=120)
        plt.close(fig)

    combined = pd.concat(all_level_dfs, ignore_index=True)
    out_csv = out_dir / "per_class_metrics_all_levels.csv"
    combined.to_csv(out_csv, index=False)
    print(f"Saved full per-class metrics (all levels): {out_csv}")


def main():
    parser = argparse.ArgumentParser(description="Evaluate a trained PhyloFuse checkpoint")
    parser.add_argument("--ckpt-dir", default=CKPT_DIR)
    parser.add_argument("--mirror-dir", default=None)
    parser.add_argument("--out-dir", default=str(Path(CKPT_DIR) / "eval"))
    args = parser.parse_args()
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    bundle = load_bundle()
    cellizer = GeoCellizer()
    loaders: DataLoaders = build_dataloaders(bundle, cellizer)
    geo_prior, srp_centroids, srp_radii = build_geo_prior_tensors(bundle, cellizer, device=DEVICE)

    model, proto_bank = build_model(bundle.n_classes_per_level, loaders.scale_cfg, cellizer, DEVICE)

    from train_utils import EMATeacher
    ema_teacher = EMATeacher(model)
    ckpt = load_best_checkpoint(args.ckpt_dir, args.mirror_dir, model, proto_bank, ema_teacher, DEVICE)

    print("\n== VALIDATION ==")
    all_true_v, all_preds_v, all_scores_v, geo_km_v, in_range_v = run_inference(
        model, loaders.val, cellizer, geo_prior, DEVICE)
    rows_v = level_rows(all_true_v, all_preds_v, all_scores_v)
    print_metrics_table(rows_v)
    geo_v = report_geo(geo_km_v, in_range_v, "val")

    print("\n== HELD-OUT TEST (never seen in training or model selection) ==")
    all_true_t, all_preds_t, all_scores_t, geo_km_t, in_range_t = run_inference(
        model, loaders.test, cellizer, geo_prior, DEVICE)
    rows_t = level_rows(all_true_t, all_preds_t, all_scores_t)
    print_metrics_table(rows_t)
    geo_t = report_geo(geo_km_t, in_range_t, "test")

    val_sp = next(r["acc"] for r in rows_v if r["level"] == "species")
    test_sp = next(r["acc"] for r in rows_t if r["level"] == "species")
    gap = val_sp - test_sp
    print(f"\n  Val vs Test species top-1: {val_sp:.2f}% vs {test_sp:.2f}%  (gap={gap:+.2f}pp)")
    if abs(gap) > 5.0:
        print("  Note: a gap this size usually means val was overfit to via model-selection "
              "decisions, or the splits differ in difficulty -- worth a closer look.")

    final_metrics = {r["level"]: r for r in rows_v}
    final_metrics["geo"] = geo_v
    test_metrics = {r["level"]: r for r in rows_t}
    test_metrics["geo"] = geo_t
    with open(out_dir / "final_eval_metrics.json", "w") as f:
        json.dump(final_metrics, f, indent=2)
    with open(out_dir / "test_eval_metrics.json", "w") as f:
        json.dump(test_metrics, f, indent=2)

    ckpt_mgr_local = CheckpointManager(args.ckpt_dir, args.mirror_dir, device=DEVICE)
    _, _, history, _, _ = ckpt_mgr_local.resume()
    plot_training_curves(history, out_dir)
    plot_confusion_matrices(all_true_t, all_preds_t, bundle.encoders, bundle.species_enc,
                             bundle.cat_lookup, bundle.n_classes_per_level, out_dir)
    plot_roc_curves(all_true_t, all_scores_t, bundle.n_classes_per_level, out_dir)
    best_worst_classes(all_true_t, all_preds_t, all_scores_t, bundle.encoders, bundle.species_enc,
                        bundle.cat_lookup, bundle.n_classes_per_level, out_dir)

    print(f"\nAll evaluation artifacts saved to {out_dir}")


if __name__ == "__main__":
    main()
