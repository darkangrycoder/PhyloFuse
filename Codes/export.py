"""
export.py
=========
Packages a trained checkpoint into a self-contained deployment folder:
  - model.safetensors        inference-ready weights (proto_bank excluded)
  - proto_bank.safetensors   optional research artifact
  - config.json              architecture + taxonomy + preprocessing config
  - id2label.json            idx -> label for every taxonomy level
  - species_lineage.json     species idx -> full taxonomy chain
  - calibration_temperatures.json  + reliability diagrams (temperature scaling)
  - species_geo_ranges.json  per-species geographic footprint (for a "nearby
    species" feature at inference time)
  - demo_config.json         recommended UI defaults (thresholds, radii)
  - app.py / README.md / requirements.txt / .gitattributes / .gitignore
    scaffolding for a Gradio Space or similar deployment target

Usage:
    python export.py --ckpt-dir ./checkpoints --out-dir ./deploy
"""
import argparse
import json
import shutil
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from safetensors import safe_open
from safetensors.torch import save_file

from checkpoint import CheckpointManager
from config import (BACKBONE_FEAT_DIM, BACKBONE_NAME, CKPT_DIR, DEVICE, EXPORT_DIR,
                     GEO_FOURIER_L, IMG_SIZE, N_LEVELS, SampleConfig, SPECIES_IDX, TAX_LEVELS)
from data_load import _cat_field, load_bundle
from model import build_model
from preprocess import GeoCellizer, build_geo_prior_tensors


def load_best(ckpt_dir, mirror_dir, model, proto_bank, device):
    best_path = Path(ckpt_dir) / "best.pt"
    if not best_path.exists() and mirror_dir:
        best_path = Path(mirror_dir) / "best.pt"
    ckpt = torch.load(best_path, map_location=device, weights_only=False)
    from train_utils import EMATeacher
    ema_teacher = EMATeacher(model)
    ema_teacher.shadow = ckpt["ema_shadow"]
    ema_teacher.apply_to(model)
    proto_bank.load_state_dict(ckpt["proto_bank"])
    model.eval()
    print(f"Loaded best checkpoint: epoch {ckpt['epoch']}  val-sp={ckpt['best_val_sp']:.2f}%")
    return ckpt


def export_weights(model, out_dir: Path):
    full_sd = model.state_dict()
    # proto_bank is only used by the training-time contrastive loss; plain
    # classification inference never calls it, so it's kept out of the
    # main weights file and saved separately as an optional artifact.
    inference_sd = {k: v.contiguous().cpu() for k, v in full_sd.items()
                     if not k.startswith("proto_bank.")}
    save_file(inference_sd, out_dir / "model.safetensors",
              metadata={"format": "pt", "framework": "pytorch"})
    print(f"Saved model.safetensors ({sum(t.numel() for t in inference_sd.values())/1e6:.1f}M params)")

    proto_sd = {k: v.contiguous().cpu() for k, v in full_sd.items()
                if k.startswith("proto_bank.") and v.dtype != torch.bool}
    if proto_sd:
        save_file(proto_sd, out_dir / "proto_bank.safetensors")
        print("Saved proto_bank.safetensors (optional, not required for inference)")


def export_config(scale_cfg, cellizer, n_classes_per_level, ckpt, n_species, out_dir: Path):
    config = {
        "architecture": "ScalablePhyloFuse",
        "backbone": BACKBONE_NAME,
        "backbone_feat_dim": BACKBONE_FEAT_DIM,
        "feat_proj_dim": scale_cfg.cfg["feat_proj_dim"],
        "head_hidden": scale_cfg.cfg["head_hidden"],
        "scale_tier": scale_cfg.tier_name,
        "geo_fourier_L": GEO_FOURIER_L,
        "geo_cellizer": {"n_lat": cellizer.n_lat, "n_lon": cellizer.n_lon, "n_cells": cellizer.n_cells},
        "image_size": IMG_SIZE,
        "normalize_mean": [0.485, 0.456, 0.406],
        "normalize_std": [0.229, 0.224, 0.225],
        "taxonomy_levels": TAX_LEVELS,
        "n_classes_per_level": n_classes_per_level,
        "species_idx_in_tax_vector": SPECIES_IDX,
        "n_species": n_species,
        "checkpoint_epoch": int(ckpt["epoch"]),
        "best_val_species_top1": float(ckpt["best_val_sp"]),
        "dataset": "iNaturalist 2021 (train_mini + val)",
        "sample_config": {
            "n_species": SampleConfig.N_SPECIES if SampleConfig.N_SPECIES else n_species,
            "train_pct_of_trainfile": SampleConfig.TRAIN_PCT_OF_TRAINFILE,
            "test_pct_of_trainfile": SampleConfig.TEST_PCT_OF_TRAINFILE,
            "val_pct_of_valfile": SampleConfig.VAL_PCT_OF_VALFILE,
        },
        "created_utc": datetime.now(timezone.utc).isoformat(),
    }
    with open(out_dir / "config.json", "w") as f:
        json.dump(config, f, indent=2)
    print("Saved config.json")
    return config


def export_label_maps(bundle, out_dir: Path):
    inv_species = {i: bundle.cat_lookup[cid]["name"] for cid, i in bundle.species_enc.items()}
    inv_encoders = {lvl: {i: v for v, i in enc.items()} for lvl, enc in bundle.encoders.items()}

    id2label = {}
    for lvl in TAX_LEVELS:
        if lvl == "name":
            id2label["species"] = {str(i): n for i, n in sorted(inv_species.items())}
        else:
            id2label[lvl] = {str(i): n for i, n in sorted(inv_encoders[lvl].items())}
    with open(out_dir / "id2label.json", "w") as f:
        json.dump(id2label, f, indent=2, ensure_ascii=False)

    species_lineage = {}
    for cid, sp_idx in bundle.species_enc.items():
        cat = bundle.cat_lookup[cid]
        species_lineage[str(sp_idx)] = {
            lvl: (_cat_field(cat, lvl) if lvl != "name" else cat["name"]) for lvl in TAX_LEVELS
        }
    with open(out_dir / "species_lineage.json", "w") as f:
        json.dump(species_lineage, f, indent=2, ensure_ascii=False)
    print("Saved id2label.json and species_lineage.json")


MODEL_PY_TEMPLATE = '''"""
PhyloFuse model architecture, self-contained for deployment (no training-repo
dependency).

    from model import ScalablePhyloFuse, PhyloProtoBank, GeoCellizer, ScaleConfig
"""
'''


def export_model_source(out_dir: Path):
    """Copies the training repo's model.py + the config classes it needs, so
    a deployment target can reconstruct the model without depending on the
    rest of the training repo."""
    shutil.copy2(Path(__file__).parent / "model.py", out_dir / "model.py")
    # Deployment doesn't need the full config.py (paths, download URLs); a
    # minimal shim keeps model.py's imports working standalone.
    shim = '''"""Minimal config shim for deployment (paths/download logic stripped)."""
import torch

DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")
BACKBONE_NAME = "{backbone}"
BACKBONE_FEAT_DIM = {feat_dim}
GEO_FOURIER_L = {fourier_l}


class ScaleConfig:
    def __init__(self, feat_proj_dim, head_hidden):
        self.tier_name = "DEPLOY"
        self.cfg = {{"feat_proj_dim": feat_proj_dim, "head_hidden": head_hidden,
                     "unfreeze_stages": 0}}
'''.format(backbone=BACKBONE_NAME, feat_dim=BACKBONE_FEAT_DIM, fourier_l=GEO_FOURIER_L)
    with open(out_dir / "config.py", "w") as f:
        f.write(shim)
    print("Saved model.py + minimal config.py shim")


def export_scaffolding(out_dir: Path, config: dict, n_species: int, ckpt, test_metrics=None):
    with open(out_dir / "requirements.txt", "w") as f:
        f.write("torch\ntimm\nsafetensors\ngradio>=4.44.0\npillow\nnumpy\nhuggingface_hub\n")

    with open(out_dir / ".gitattributes", "w") as f:
        f.write("*.safetensors filter=lfs diff=lfs merge=lfs -text\n"
                 "*.pt filter=lfs diff=lfs merge=lfs -text\n"
                 "*.bin filter=lfs diff=lfs merge=lfs -text\n"
                 "*.png filter=lfs diff=lfs merge=lfs -text\n")

    with open(out_dir / ".gitignore", "w") as f:
        f.write("__pycache__/\n*.pyc\n.ipynb_checkpoints/\n.DS_Store\n*.log\n")

    app_stub = '''"""
PhyloFuse deployment entry point (Gradio). Placeholder: fill in the real
predict() logic once ready.
"""
import json
import torch
from safetensors.torch import load_file
from PIL import Image
import torchvision.transforms as T
import gradio as gr

from model import ScalablePhyloFuse, PhyloProtoBank, GeoCellizer, ScaleConfig

with open("config.json") as f:
    CFG = json.load(f)
with open("id2label.json") as f:
    ID2LABEL = json.load(f)

DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")

cellizer = GeoCellizer(n_lat=CFG["geo_cellizer"]["n_lat"], n_lon=CFG["geo_cellizer"]["n_lon"])
scale_cfg = ScaleConfig(CFG["feat_proj_dim"], CFG["head_hidden"])
proto_bank = PhyloProtoBank(CFG["n_classes_per_level"][6], CFG["n_classes_per_level"][5],
                              CFG["n_classes_per_level"][4], CFG["feat_proj_dim"])
model = ScalablePhyloFuse(CFG["n_classes_per_level"], proto_bank, scale_cfg, cellizer,
                            backbone_name=CFG["backbone"], backbone_feat_dim=CFG["backbone_feat_dim"])
state_dict = load_file("model.safetensors")
model.load_state_dict(state_dict, strict=False)  # strict=False: proto_bank not in this file
model.to(DEVICE).eval()

transform = T.Compose([
    T.Resize(CFG["image_size"] + 32), T.CenterCrop(CFG["image_size"]),
    T.ToTensor(), T.Normalize(CFG["normalize_mean"], CFG["normalize_std"]),
])


def predict(image: Image.Image):
    raise NotImplementedError("Inference logic not yet written")


demo = gr.Interface(fn=predict, inputs=gr.Image(type="pil"), outputs="label",
                     title="PhyloFuse (WIP)", description="App logic coming soon.")

if __name__ == "__main__":
    demo.launch()
'''
    with open(out_dir / "app.py", "w") as f:
        f.write(app_stub)

    test_line = ""
    if test_metrics and "species" in test_metrics:
        test_line = f"- Held-out test species top-1: {test_metrics['species']['acc']:.2f}%"

    readme = f"""---
title: PhyloFuse
emoji: 🧬
colorFrom: green
colorTo: blue
sdk: gradio
sdk_version: 4.44.0
app_file: app.py
pinned: false
license: mit
short_description: Hierarchical {N_LEVELS}-level taxonomy species classifier (iNat2021)
---

# PhyloFuse

Hierarchical species classifier trained on a {n_species:,}-species subset of
**iNaturalist 2021**, predicting all **{N_LEVELS} taxonomy levels** simultaneously
(kingdom -> phylum -> class -> order -> family -> genus -> species ->
supercategory / common name / specific epithet), with a geo-conditioning
branch (GeoFourierFiLM) that self-estimates location and refines predictions
using a learned per-species geographic range prior.

## Architecture
- Backbone: `{config["backbone"]}` (timm, ConvNeXtV2)
- Feature projection: {config["feat_proj_dim"]}-d, LayerNorm + GELU
- Geo conditioning: Fourier-featurized lat/lon FiLM modulation, self-estimated
  from a rough geo-cell head (no external location input required at inference)
- {N_LEVELS} independent classification heads on the shared, geo-conditioned feature
- Contrastive prototype bank (species/genus/family), training-time only

## Files in this repo
| File | Purpose |
|---|---|
| `model.py` | Self-contained architecture source |
| `model.safetensors` | Inference-ready weights (best checkpoint, EMA-applied) |
| `proto_bank.safetensors` | Optional: contrastive prototypes, not required for inference |
| `config.json` | Architecture hyperparameters, taxonomy sizes, preprocessing |
| `id2label.json` | idx -> label for all {N_LEVELS} taxonomy levels |
| `species_lineage.json` | species idx -> full taxonomy chain |
| `species_geo_ranges.json` | per-species geographic footprint |
| `calibration_temperatures.json` | per-level temperature-scaling values |
| `demo_config.json` | recommended UI defaults |
| `app.py` | Gradio entry point (placeholder) |

## Checkpoint used
- Epoch {int(ckpt['epoch'])}, best validation species top-1: {float(ckpt['best_val_sp']):.2f}%
{test_line}

## Intended use & limitations
Research / biodiversity-classification prototype. Not validated for
production or safety-critical use. Geo-refinement assumes the input image's
location distribution resembles training-time coverage; under-represented
species/regions will perform worse.
"""
    with open(out_dir / "README.md", "w") as f:
        f.write(readme)
    print("Saved app.py + README.md + requirements.txt + .gitattributes + .gitignore")


# ────────────────────────────────────────────────────────────
# Calibration (temperature scaling)
# ────────────────────────────────────────────────────────────
def fit_temperature(logits: torch.Tensor, labels: torch.Tensor, max_iter=50) -> float:
    T_param = torch.nn.Parameter(torch.ones(1) * 1.5)
    optimizer = torch.optim.LBFGS([T_param], lr=0.01, max_iter=max_iter)

    def closure():
        optimizer.zero_grad()
        loss = F.cross_entropy(logits / T_param, labels)
        loss.backward()
        return loss

    optimizer.step(closure)
    return float(T_param.detach().clamp(min=0.05).item())


def expected_calibration_error(probs: torch.Tensor, labels: torch.Tensor, n_bins=15):
    confidences, preds = probs.max(dim=1)
    accuracies = preds.eq(labels)
    bin_edges = np.linspace(0, 1, n_bins + 1)
    bin_acc, bin_conf, bin_count = [], [], []
    ece = 0.0
    for i in range(n_bins):
        lo, hi = bin_edges[i], bin_edges[i + 1]
        mask = (confidences > lo) & (confidences <= hi)
        if mask.sum() > 0:
            acc = accuracies[mask].float().mean().item()
            conf = confidences[mask].mean().item()
            ece += (mask.float().mean().item()) * abs(acc - conf)
        else:
            acc, conf = 0.0, 0.0
        bin_acc.append(acc); bin_conf.append(conf); bin_count.append(int(mask.sum()))
    return ece, bin_acc, bin_conf, bin_count


def run_calibration(model, val_loader, device, out_dir: Path):
    """Fits a per-taxonomy-level temperature on validation logits and saves
    calibration_temperatures.json + reliability diagrams. app.py should
    divide logits by calibration_temperatures[level] BEFORE softmax."""
    calib_dir = out_dir / "eval" / "calibration"
    calib_dir.mkdir(parents=True, exist_ok=True)

    all_logits = {i: [] for i in range(N_LEVELS)}
    all_labels = {i: [] for i in range(N_LEVELS)}
    with torch.no_grad():
        for imgs, tax, _ in val_loader:
            imgs = imgs.to(device).to(memory_format=torch.channels_last)
            tax = tax.to(device)
            out = model(imgs)
            for i in range(N_LEVELS):
                all_logits[i].append(out["logits_list"][i].float().cpu())
                all_labels[i].append(tax[:, i].cpu())

    calibration_temperatures = {}
    calibration_summary = []
    for i, lvl_name in enumerate(TAX_LEVELS):
        lvl_label = lvl_name if lvl_name != "name" else "species"
        logits = torch.cat(all_logits[i])
        labels = torch.cat(all_labels[i])

        T_val = fit_temperature(logits, labels)
        calibration_temperatures[lvl_label] = round(T_val, 4)

        probs_raw = F.softmax(logits, dim=1)
        probs_calib = F.softmax(logits / T_val, dim=1)
        ece_raw, ba_r, _, _ = expected_calibration_error(probs_raw, labels)
        ece_calib, ba_c, _, _ = expected_calibration_error(probs_calib, labels)
        calibration_summary.append({"level": lvl_label, "temperature": round(T_val, 4),
                                     "ece_before": round(ece_raw, 4), "ece_after": round(ece_calib, 4)})

        fig, axes = plt_subplots_reliability(ba_r, ba_c, T_val, ece_raw, ece_calib, lvl_label)
        fig.savefig(calib_dir / f"reliability_{lvl_label}.png", dpi=120)
        import matplotlib.pyplot as plt
        plt.close(fig)
        print(f"[{lvl_label:16s}] T={T_val:.3f}   ECE {ece_raw:.3f} -> {ece_calib:.3f}")

    with open(out_dir / "calibration_temperatures.json", "w") as f:
        json.dump(calibration_temperatures, f, indent=2)
    import pandas as pd
    pd.DataFrame(calibration_summary).to_csv(calib_dir / "calibration_summary.csv", index=False)
    print("Saved calibration_temperatures.json + reliability diagrams")
    return calibration_temperatures


def plt_subplots_reliability(ba_before, ba_after, T_val, ece_before, ece_after, lvl_label):
    import matplotlib.pyplot as plt
    fig, axes = plt.subplots(1, 2, figsize=(11, 4.2))
    for ax, ba, ece, title in [(axes[0], ba_before, ece_before, "Before (T=1.0)"),
                                (axes[1], ba_after, ece_after, f"After (T={T_val:.2f})")]:
        centers = np.linspace(0.033, 0.967, 15)
        ax.bar(centers, ba, width=0.06, color="#4C72B0", edgecolor="black", label="accuracy")
        ax.plot([0, 1], [0, 1], "k--", linewidth=1, label="perfect calibration")
        ax.set_xlim(0, 1); ax.set_ylim(0, 1)
        ax.set_xlabel("Confidence"); ax.set_ylabel("Accuracy")
        ax.set_title(f"{title}  ECE={ece:.3f}"); ax.legend(fontsize=8)
    plt.suptitle(f"Reliability Diagram — {lvl_label}", fontsize=13, fontweight="bold")
    plt.tight_layout()
    return fig, axes


# ────────────────────────────────────────────────────────────
# Geo-range index + demo defaults
# ────────────────────────────────────────────────────────────
def export_geo_and_demo_config(bundle, cellizer, geo_prior, n_classes_per_level,
                                 calibration_temperatures, out_dir: Path):
    from collections import defaultdict
    by_sp_raw = defaultdict(list)
    for rec_set in (bundle.train_records, bundle.val_records, bundle.test_records):
        for r in rec_set:
            if r["has_geo"]:
                by_sp_raw[r["species_idx"]].append((r["lat"], r["lon"]))

    MIN_OBS = 3
    species_geo_ranges = {}
    for sp_idx, coords in by_sp_raw.items():
        lats = np.array([c[0] for c in coords])
        lons = np.array([c[1] for c in coords])
        lat_center = float(lats.mean())
        lon_rad = np.radians(lons)
        lon_center = float(np.degrees(np.arctan2(np.sin(lon_rad).mean(), np.cos(lon_rad).mean())))
        species_geo_ranges[str(sp_idx)] = {
            "lat_center": round(lat_center, 4), "lon_center": round(lon_center, 4),
            "lat_std": round(float(lats.std()), 4), "lon_std": round(float(lons.std()), 4),
            "n_obs": len(coords), "low_confidence": len(coords) < MIN_OBS,
        }
    with open(out_dir / "species_geo_ranges.json", "w") as f:
        json.dump(species_geo_ranges, f, indent=2)
    n_with_geo = len(species_geo_ranges)
    n_low_conf = sum(1 for v in species_geo_ranges.values() if v["low_confidence"])
    print(f"species_geo_ranges.json: {n_with_geo}/{len(bundle.selected)} species have geo data "
          f"({n_low_conf} flagged low_confidence, <{MIN_OBS} observations)")

    # Prototype-bank sanity check
    try:
        with safe_open(out_dir / "proto_bank.safetensors", framework="pt") as sf:
            species_protos = sf.get_tensor("proto_bank.species_protos")
        norms = species_protos.norm(dim=1)
        n_seen = int((norms > 1e-6).sum())
        print(f"proto_bank species prototypes: {n_seen}/{species_protos.shape[0]} populated")
    except Exception:
        pass

    confidence_thresholds = {}
    for i, lvl_name in enumerate(TAX_LEVELS):
        lvl_label = lvl_name if lvl_name != "name" else "species"
        chance = 1.0 / n_classes_per_level[i]
        confidence_thresholds[lvl_label] = round(min(0.5, chance * 3), 4)

    demo_config = {
        "nearby_species": {"radius_km_default": 200, "radius_km_min": 25, "radius_km_max": 1000,
                            "exclude_predicted_species": True, "max_results": 15},
        "geo_estimate": {"prefer_exif_gps_for_nearby_query": True, "always_show_model_estimate": True,
                          "note": "EXIF GPS (if present) is used for the nearby-species search since "
                                  "it's ground truth; the model's own geo estimate is shown regardless."},
        "confidence": {"per_level_uncertain_threshold": confidence_thresholds,
                        "note": "Flag a level's prediction 'uncertain' if calibrated confidence "
                                "falls below this (3x chance-level, capped at 0.5)."},
        "similar_species": {"top_k": 8, "min_cosine_sim": 0.3,
                              "note": "Uses proto_bank species_protos; filter zero-norm rows first."},
    }
    with open(out_dir / "demo_config.json", "w") as f:
        json.dump(demo_config, f, indent=2)
    print("Saved demo_config.json")


def main():
    parser = argparse.ArgumentParser(description="Export a trained PhyloFuse checkpoint for deployment")
    parser.add_argument("--ckpt-dir", default=CKPT_DIR)
    parser.add_argument("--mirror-dir", default=None)
    parser.add_argument("--out-dir", default=EXPORT_DIR)
    parser.add_argument("--skip-calibration", action="store_true")
    args = parser.parse_args()

    out_dir = Path(args.out_dir)
    if out_dir.exists():
        shutil.rmtree(out_dir)
    out_dir.mkdir(parents=True)

    bundle = load_bundle()
    cellizer = GeoCellizer()
    geo_prior, srp_centroids, srp_radii = build_geo_prior_tensors(bundle, cellizer, device=DEVICE)

    from config import ScaleConfig
    scale_cfg = ScaleConfig(len(bundle.selected), len(bundle.train_records))
    model, proto_bank = build_model(bundle.n_classes_per_level, scale_cfg, cellizer, DEVICE)
    ckpt = load_best(args.ckpt_dir, args.mirror_dir, model, proto_bank, DEVICE)

    export_weights(model, out_dir)
    config = export_config(scale_cfg, cellizer, bundle.n_classes_per_level, ckpt, len(bundle.selected), out_dir)
    export_label_maps(bundle, out_dir)
    export_model_source(out_dir)

    test_metrics = None
    test_metrics_path = Path(args.ckpt_dir) / "eval" / "test_eval_metrics.json"
    if test_metrics_path.exists():
        with open(test_metrics_path) as f:
            test_metrics = json.load(f)

    export_scaffolding(out_dir, config, len(bundle.selected), ckpt, test_metrics)

    calibration_temperatures = {}
    if not args.skip_calibration:
        from preprocess import build_dataloaders
        loaders = build_dataloaders(bundle, cellizer)
        calibration_temperatures = run_calibration(model, loaders.val, DEVICE, out_dir)

    export_geo_and_demo_config(bundle, cellizer, geo_prior, bundle.n_classes_per_level,
                                calibration_temperatures, out_dir)

    # Carry over evaluation artifacts if evaluate.py has already been run
    eval_src = Path(args.ckpt_dir) / "eval"
    if eval_src.exists():
        shutil.copytree(eval_src, out_dir / "eval", dirs_exist_ok=True)
        print(f"Copied evaluation artifacts from {eval_src}")

    n_files = sum(1 for p in out_dir.rglob("*") if p.is_file())
    print(f"\nExported {n_files} files to {out_dir}")


if __name__ == "__main__":
    main()
