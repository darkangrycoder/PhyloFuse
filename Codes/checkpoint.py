"""
checkpoint.py
=============
Fault-tolerant checkpoint manager, designed for long/interruptible training
runs (e.g. Colab sessions that can be cut off, or spot instances).

Save strategy (3 layers):
  1. Every epoch  -> CKPT_DIR/epoch_NNN.pt   (local, fast)
  2. Best model   -> CKPT_DIR/best.pt        (local)
  3. Both optionally mirrored to a secondary directory (e.g. a mounted
     network drive) after every save, so training can resume even if the
     primary local disk is wiped between sessions.

Mid-epoch saves (every STEP_SAVE_EVERY steps) go to CKPT_DIR/mid_epoch.pt
(overwritten each time), so a run can resume from partway through a large
epoch instead of losing the whole epoch.
"""
import shutil
from pathlib import Path

import torch


class CheckpointManager:
    """
    Resume logic: CheckpointManager.resume() searches for the latest
    available checkpoint in this priority order:
        mirror epoch_NNN.pt  ->  local epoch_NNN.pt  ->  mid_epoch.pt
    and returns (start_epoch, best_val_sp, history, mid_state, epoch_state)
    so the training loop continues exactly where it stopped.
    """
    STEP_SAVE_EVERY = 500  # mid-epoch save frequency (steps)

    def __init__(self, local_dir, mirror_dir=None, device="cpu"):
        self.local = Path(local_dir)
        self.mirror = Path(mirror_dir) if mirror_dir else None
        self.device = device
        self.local.mkdir(parents=True, exist_ok=True)
        if self.mirror:
            self.mirror.mkdir(parents=True, exist_ok=True)

    def _safe_save(self, payload, path: Path):
        """Atomic save: write to .tmp then rename, avoids corrupt files on interrupt."""
        tmp = path.with_suffix(".tmp")
        torch.save(payload, tmp)
        tmp.rename(path)

    def _mirror_copy(self, local_path: Path):
        if self.mirror is None:
            return
        try:
            shutil.copy2(local_path, self.mirror / local_path.name)
        except Exception as e:
            print(f"  [WARN] Mirror copy failed: {e}")

    def save_epoch(self, epoch, model, proto_bank, ema_teacher, optimizer,
                   scheduler, scaler, history, best_val_sp, freeze_ctrl):
        payload = {
            "epoch": epoch + 1,  # next epoch to run
            "model": model.state_dict(),
            "proto_bank": proto_bank.state_dict(),
            "ema_shadow": ema_teacher.shadow,
            "optimizer": optimizer.state_dict(),
            "scheduler": scheduler.state_dict(),
            "scaler": scaler.state_dict(),
            "history": history,
            "best_val_sp": best_val_sp,
            "freeze_ema": freeze_ctrl.ema,
            "freeze_frozen": freeze_ctrl.frozen,
        }
        ep_path = self.local / f"epoch_{epoch+1:03d}.pt"
        self._safe_save(payload, ep_path)
        self._mirror_copy(ep_path)

        # Keep only the last 3 epoch checkpoints locally (save disk)
        for f in sorted(self.local.glob("epoch_*.pt"))[:-3]:
            f.unlink(missing_ok=True)

        print(f"  [CKPT] Saved epoch {epoch+1} -> {ep_path.name}"
              + ("  + mirror" if self.mirror else ""))
        return ep_path

    def save_best(self, epoch, model, proto_bank, ema_teacher, history, best_val_sp):
        payload = {
            "epoch": epoch + 1, "model": model.state_dict(),
            "proto_bank": proto_bank.state_dict(), "ema_shadow": ema_teacher.shadow,
            "history": history, "best_val_sp": best_val_sp,
        }
        bp = self.local / "best.pt"
        self._safe_save(payload, bp)
        self._mirror_copy(bp)
        print(f"  [BEST] val-sp={best_val_sp:.2f}%  saved -> best.pt" + ("  + mirror" if self.mirror else ""))

    def save_mid_epoch(self, epoch, step, model, proto_bank, ema_teacher,
                        optimizer, scaler, ep_losses, tr_correct, tr_total, history):
        payload = {
            "epoch": epoch, "step": step,
            "model": model.state_dict(), "proto_bank": proto_bank.state_dict(),
            "ema_shadow": ema_teacher.shadow, "optimizer": optimizer.state_dict(),
            "scaler": scaler.state_dict(),
            "ep_losses": dict(ep_losses),
            "tr_correct": tr_correct, "tr_total": tr_total,
            "history": history,
        }
        mp = self.local / "mid_epoch.pt"
        self._safe_save(payload, mp)
        # Mirror mid-epoch every 5th mid-save to avoid hammering I/O
        if (step // self.STEP_SAVE_EVERY) % 5 == 0:
            self._mirror_copy(mp)

    def resume(self):
        """Returns (start_epoch, best_val_sp, history, mid_state_or_None, epoch_state_or_None)."""
        def _load(p):
            try:
                return torch.load(p, map_location=self.device, weights_only=False)
            except Exception:
                return None

        mirror_epochs = sorted(self.mirror.glob("epoch_*.pt")) if self.mirror else []
        local_epochs = sorted(self.local.glob("epoch_*.pt"))
        candidates = mirror_epochs + local_epochs  # mirror preferred

        for ck in reversed(candidates):  # most recent first
            d = _load(ck)
            if d and "epoch" in d:
                print(f"  [RESUME] Found epoch checkpoint: {ck}")
                return d["epoch"], d["best_val_sp"], d["history"], None, d

        mid_candidates = [self.local / "mid_epoch.pt"]
        if self.mirror:
            mid_candidates.append(self.mirror / "mid_epoch.pt")
        for mid_path in mid_candidates:
            d = _load(mid_path)
            if d and "epoch" in d:
                print(f"  [RESUME] Found mid-epoch checkpoint at step {d['step']}")
                return d["epoch"], 0.0, d.get("history", []), d, None

        print("  [RESUME] No checkpoint found — starting from scratch.")
        return 0, 0.0, [], None, None
