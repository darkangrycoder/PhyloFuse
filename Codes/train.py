"""
train.py
========
Main training entry point. Wires together:
    data_load.py  -> DatasetBundle (species selection, encoders, records)
    preprocess.py -> GeoCellizer, SpeciesRangePrior, DataLoaders
    model.py      -> ScalablePhyloFuse + PhyloProtoBank
    losses.py     -> PhyloFuseLossV5
    train_utils / checkpoint / metrics -> the training loop itself

Usage:
    python train.py --epochs 40
    python train.py --epochs 40 --n-species 0          # full ~10k-species scale
    python train.py --resume                            # (default) resume if a checkpoint exists
    python train.py --wandb                             # log to Weights & Biases

Weights & Biases: set WANDB_API_KEY as an environment variable if you want
to log in non-interactively. Never hardcode API keys in source files.
"""
import argparse
import os
import time
from collections import defaultdict
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from sklearn.metrics import accuracy_score
from torch.optim import AdamW
from torch.optim.lr_scheduler import CosineAnnealingWarmRestarts
from torch.optim.swa_utils import AveragedModel, SWALR
from tqdm.auto import tqdm

from checkpoint import CheckpointManager
from config import (AUTOCAST_DTYPE, CKPT_DIR, DEVICE, DRIVE_CKPT_DIR, N_LEVELS,
                     SampleConfig, TAX_LEVELS, make_scaler)
from data_load import build_dataset_bundle, build_sp_mappings, save_bundle
from losses import build_loss, build_tpcl_W
from metrics import compute_metrics
from model import build_model
from preprocess import GeoCellizer, build_dataloaders, build_geo_prior_tensors
from train_utils import (EMATeacher, PerLevelFreezeController, WeightGradMonitor,
                          dropout_schedule, get_cw, get_srp_w, haversine_km_torch, mixup_cutmix)


def maybe_init_wandb(use_wandb: bool, scale_cfg, n_species: int, epochs: int, img_size: int):
    if not use_wandb:
        return None
    try:
        import wandb
    except ImportError:
        print("  wandb not installed -- `pip install wandb` to enable. Continuing without it.")
        return None

    api_key = os.environ.get("WANDB_API_KEY")
    if api_key:
        wandb.login(key=api_key)
    elif wandb.api.api_key is None:
        print("  No WANDB_API_KEY env var found -- run `wandb login` manually, "
              "or omit --wandb. Continuing without it.")
        return None

    wandb.init(
        project="phylofuse-inat2021",
        name=f"{scale_cfg.tier_name}_{n_species}sp_{int(time.time())}",
        config=dict(n_species=n_species, tier=scale_cfg.tier_name, img_size=img_size,
                    batch=scale_cfg.cfg["batch"], lr=scale_cfg.cfg["lr"], wd=scale_cfg.cfg["wd"],
                    epochs=epochs, tax_levels=TAX_LEVELS),
    )
    print(f"[OK] wandb run: {wandb.run.url}")
    return wandb


def main():
    parser = argparse.ArgumentParser(description="Train PhyloFuse on iNaturalist 2021")
    parser.add_argument("--epochs", type=int, default=40)
    parser.add_argument("--n-species", type=int, default=SampleConfig.N_SPECIES,
                         help="0 = full scale (~10k species)")
    parser.add_argument("--ckpt-dir", default=CKPT_DIR)
    parser.add_argument("--mirror-dir", default=DRIVE_CKPT_DIR)
    parser.add_argument("--no-resume", action="store_true", help="Ignore existing checkpoints, start fresh")
    parser.add_argument("--no-mixup", action="store_true")
    parser.add_argument("--monitor-every", type=int, default=200)
    parser.add_argument("--wandb", action="store_true")
    args = parser.parse_args()

    SampleConfig.N_SPECIES = args.n_species
    USE_MIXUP = not args.no_mixup

    # ── 1. Data ──────────────────────────────────────────────
    bundle = build_dataset_bundle(cfg=SampleConfig)
    save_bundle(bundle)

    cellizer = GeoCellizer()
    loaders = build_dataloaders(bundle, cellizer)
    scale_cfg = loaders.scale_cfg

    geo_prior, srp_centroids, srp_radii = build_geo_prior_tensors(bundle, cellizer, device=DEVICE)

    # ── 2. Model ─────────────────────────────────────────────
    model, proto_bank = build_model(bundle.n_classes_per_level, scale_cfg, cellizer, DEVICE)

    # ── 3. Loss ──────────────────────────────────────────────
    sp2g, sp2f, sp2o, sp2c, sp2p, sp2k = build_sp_mappings(
        bundle.selected, bundle.species_enc, bundle.encoders, bundle.cat_lookup)
    W_fixed = build_tpcl_W(sp2g, sp2f, len(bundle.selected))
    criterion = build_loss(bundle.n_classes_per_level, sp2g, sp2f, sp2o, sp2c, sp2p, sp2k,
                            W_fixed, srp_centroids, srp_radii, bundle.train_records, DEVICE)

    # ── 4. Optimizer / schedulers ────────────────────────────
    EPOCHS = args.epochs
    ACCUM_STEPS = scale_cfg.cfg["accum_steps"]
    N_SP = bundle.n_classes_per_level[6]

    trainable = [p for p in model.parameters() if p.requires_grad]
    optimizer = AdamW(trainable, lr=scale_cfg.cfg["lr"], weight_decay=scale_cfg.cfg["wd"])
    scheduler = CosineAnnealingWarmRestarts(optimizer, T_0=10, T_mult=1)
    ema_teacher = EMATeacher(model, decay=0.999)
    freeze_ctrl = PerLevelFreezeController(model, criterion)
    swa_start = int(EPOCHS * 0.8)
    swa_model = AveragedModel(model)
    swa_sched = SWALR(optimizer, swa_lr=scale_cfg.cfg["lr"] * 0.1)
    scaler = make_scaler()
    wg_monitor = WeightGradMonitor(model, every=args.monitor_every)

    # ── 5. Resume ─────────────────────────────────────────────
    ckpt_mgr = CheckpointManager(args.ckpt_dir, args.mirror_dir, device=DEVICE)
    if args.no_resume:
        start_epoch, best_val_sp, history, mid_state, epoch_state = 0, 0.0, [], None, None
    else:
        start_epoch, best_val_sp, history, mid_state, epoch_state = ckpt_mgr.resume()

    if epoch_state:
        model.load_state_dict(epoch_state["model"])
        proto_bank.load_state_dict(epoch_state["proto_bank"])
        ema_teacher.shadow = epoch_state["ema_shadow"]
        optimizer.load_state_dict(epoch_state["optimizer"])
        scheduler.load_state_dict(epoch_state["scheduler"])
        scaler.load_state_dict(epoch_state["scaler"])
        freeze_ctrl.ema = epoch_state.get("freeze_ema", freeze_ctrl.ema)
        freeze_ctrl.frozen = epoch_state.get("freeze_frozen", freeze_ctrl.frozen)
        print(f"  Resumed from epoch {start_epoch}  best_val_sp={best_val_sp:.2f}%")
    if mid_state:
        model.load_state_dict(mid_state["model"])
        proto_bank.load_state_dict(mid_state["proto_bank"])
        ema_teacher.shadow = mid_state["ema_shadow"]
        optimizer.load_state_dict(mid_state["optimizer"])
        scaler.load_state_dict(mid_state["scaler"])
        history = mid_state.get("history", [])
        print(f"  Resumed from mid-epoch {start_epoch} step {mid_state['step']}")

    wandb = maybe_init_wandb(args.wandb, scale_cfg, len(bundle.selected), EPOCHS, 224)

    print(f"\nStarting from epoch {start_epoch+1}/{EPOCHS}  accum={ACCUM_STEPS}  mixup={USE_MIXUP}")
    print(f"{'Ep':>3} {'Loss':>7} {'Tr-sp':>6} {'V-sp':>6} {'V-ge':>6} "
          f"{'V-ki':>6} {'GeoKM':>7} {'InRange%':>9} {'Heads':>8}")
    print("-" * 78)

    # ── 6. Training loop ─────────────────────────────────────
    for epoch in range(start_epoch, EPOCHS):
        model.train()
        cw = get_cw(epoch)
        srp_w = get_srp_w(epoch)
        dp = dropout_schedule(epoch, EPOCHS)
        for h in model.hier_head:
            h.set_dropout(dp)

        ep_losses = defaultdict(float)
        tr_correct = tr_total = 0
        pbar = tqdm(loaders.train, desc=f"Ep{epoch+1:02d}/{EPOCHS} train", leave=False, ncols=95)
        optimizer.zero_grad()

        for step, (imgs, tax, geo_t) in enumerate(pbar):
            imgs = imgs.to(DEVICE, non_blocking=True).to(memory_format=torch.channels_last)
            tax = tax.to(DEVICE, non_blocking=True)
            geo_t = {k: v.to(DEVICE, non_blocking=True) for k, v in geo_t.items()}

            mixup_soft = None
            if USE_MIXUP and torch.rand(1).item() < 0.5:
                imgs, soft_sp = mixup_cutmix(imgs, tax[:, 6], N_SP, criterion.eps_hls)
                mixup_soft = {"species": soft_sp}

            with torch.autocast(device_type="cuda", dtype=AUTOCAST_DTYPE, enabled=torch.cuda.is_available()):
                out = model(imgs, training=True, tax_labels=tax)
                loss, ld = criterion(out, tax, geo_t, proto_bank, model,
                                      tpcl_w=cw, inh_w=cw, srp_w=srp_w, mixup_soft=mixup_soft)
                loss = loss / ACCUM_STEPS

            scaler.scale(loss).backward()

            if (step + 1) % ACCUM_STEPS == 0:
                scaler.unscale_(optimizer)
                nn.utils.clip_grad_norm_(trainable, 1.0)
                # Read gradients right after unscale + clip, before zero_grad
                # wipes .grad -- see WeightGradMonitor docstring.
                wg_monitor.report(epoch, step, ld)
                scaler.step(optimizer)
                scaler.update()
                optimizer.zero_grad()
                ema_teacher.update(model)

            for k, v in ld.items():
                ep_losses[k] += v
            if mixup_soft is None:
                tr_correct += (out["logits_list"][6].argmax(1) == tax[:, 6]).sum().item()
                tr_total += imgs.size(0)
            pbar.set_postfix(loss=f"{ld['total']:.3f}", srp=f"{ld.get('srp', 0):.3f}")

            if (step + 1) % CheckpointManager.STEP_SAVE_EVERY == 0:
                ckpt_mgr.save_mid_epoch(epoch, step, model, proto_bank, ema_teacher,
                                         optimizer, scaler, ep_losses, tr_correct, tr_total, history)

        # ── Validate with EMA weights ────────────────────────
        raw_state = {k: v.clone() for k, v in model.state_dict().items()}
        ema_teacher.apply_to(model)
        model.eval()

        all_preds = {i: [] for i in range(N_LEVELS)}
        all_true = {i: [] for i in range(N_LEVELS)}
        sp_scores = []
        geo_km = []
        in_range_n = geo_valid_n = n_val = 0

        with torch.no_grad():
            for imgs, tax, geo_t in tqdm(loaders.val, desc=f"Ep{epoch+1:02d}/{EPOCHS} val", leave=False, ncols=95):
                imgs = imgs.to(DEVICE, non_blocking=True).to(memory_format=torch.channels_last)
                tax = tax.to(DEVICE, non_blocking=True)
                geo_t = {k: v.to(DEVICE, non_blocking=True) for k, v in geo_t.items()}

                with torch.autocast(device_type="cuda", dtype=AUTOCAST_DTYPE, enabled=torch.cuda.is_available()):
                    out = model(imgs)

                for i in range(N_LEVELS):
                    all_preds[i].extend(out["logits_list"][i].argmax(1).cpu().tolist())
                    all_true[i].extend(tax[:, i].cpu().tolist())
                sp_scores.append(F.softmax(out["logits_list"][6].float(), dim=1).cpu().numpy())

                cl_f, res_f = out["geo_refined"]
                best_cell = cl_f.argmax(1)
                for b in range(imgs.size(0)):
                    if geo_t["valid"][b] < 0.5:
                        continue
                    ci = best_cell[b].item()
                    clat, clon = cellizer.cell_center(ci)
                    pred_lat_raw = clat + res_f[b, 0].item() * 5.0
                    pred_lon_raw = clon + res_f[b, 1].item() * 10.0
                    pred_sp = out["logits_list"][6][b].argmax().item()

                    pred_lat, pred_lon, _ = geo_prior.refine(pred_sp, pred_lat_raw, pred_lon_raw)
                    t_lat, t_lon = geo_t["lat"][b].item(), geo_t["lon"][b].item()
                    km = haversine_km_torch(torch.tensor([pred_lat]), torch.tensor([pred_lon]),
                                             torch.tensor([t_lat]), torch.tensor([t_lon])).item()
                    geo_km.append(km)
                    if geo_prior.in_range(pred_sp, pred_lat, pred_lon, multiplier=2.0):
                        in_range_n += 1
                    geo_valid_n += 1
                n_val += imgs.size(0)

        model.load_state_dict(raw_state)  # restore training weights

        val_accs = [accuracy_score(all_true[i], all_preds[i]) * 100 for i in range(N_LEVELS)]
        freeze_events = freeze_ctrl.update(val_accs, epoch)
        if epoch >= swa_start:
            swa_model.update_parameters(model)
            swa_sched.step()
        else:
            scheduler.step()

        avg_loss = ep_losses["total"] / len(loaders.train)
        tr_sp = tr_correct / max(tr_total, 1) * 100
        geo_med = float(np.median(geo_km)) if geo_km else 0.0
        in_range_p = in_range_n / max(geo_valid_n, 1) * 100

        print(f"{epoch+1:>3d} {avg_loss:>7.3f} {tr_sp:>6.1f} {val_accs[6]:>6.1f} "
              f"{val_accs[5]:>6.1f} {val_accs[0]:>6.1f} {geo_med:>7.1f} "
              f"{in_range_p:>9.1f} {freeze_ctrl.status():>8}")
        print(f"       curriculum: cw={cw:.2f}  srp_w={srp_w:.2f}"
              + ("  (SRP inactive -- geo head still warming up)" if srp_w == 0.0 else ""))
        for ev in freeze_events:
            print(f"       {ev}")

        sp_arr = np.vstack(sp_scores) if sp_scores else np.zeros((1, N_SP))
        mets = compute_metrics(all_true[6], all_preds[6], "species", sp_arr)
        history.append({
            "epoch": epoch + 1, "loss": avg_loss, "tr_sp": tr_sp,
            "geo_median_km": geo_med, "in_range_pct": in_range_p, "cw": cw, "srp_w": srp_w,
            "lr": optimizer.param_groups[0]["lr"],
            **{f"v_{TAX_LEVELS[i]}": val_accs[i] for i in range(N_LEVELS)},
            **{k: ep_losses[k] / len(loaders.train) for k in ep_losses},
            **mets,
        })

        if wandb:
            wandb.log(history[-1], step=epoch + 1)

        ckpt_mgr.save_epoch(epoch, model, proto_bank, ema_teacher, optimizer, scheduler,
                             scaler, history, best_val_sp, freeze_ctrl)
        if val_accs[6] > best_val_sp:
            best_val_sp = val_accs[6]
            ckpt_mgr.save_best(epoch, model, proto_bank, ema_teacher, history, best_val_sp)

    print("-" * 78)
    print(f"Training complete.  Best val species top-1: {best_val_sp:.2f}%")
    if wandb:
        wandb.finish()


if __name__ == "__main__":
    main()
