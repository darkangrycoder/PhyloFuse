"""
train_utils.py
===============
Small, composable training-loop helpers: EMA teacher weights, a per-level
head-freezing controller, a weight/gradient health monitor, mixup/cutmix,
and the curriculum-weight schedules used by train.py.
"""
import math
import random

import numpy as np
import torch
import torch.nn.functional as F

from config import N_LEVELS, NEW_LEVEL_IDX, TAX_LEVELS


class EMATeacher:
    """Exponential moving average of model weights, used for validation
    (EMA weights are typically smoother/more accurate than the raw
    in-training weights) and for the final checkpoint."""

    def __init__(self, model, decay=0.999):
        self.decay = decay
        self.shadow = {k: v.clone().detach() for k, v in model.state_dict().items()}

    @torch.no_grad()
    def update(self, model):
        for k, v in model.state_dict().items():
            if v.dtype.is_floating_point:
                self.shadow[k].mul_(self.decay).add_(v.detach(), alpha=1 - self.decay)
            else:
                self.shadow[k] = v.clone()

    def apply_to(self, m):
        m.load_state_dict(self.shadow, strict=True)


class PerLevelFreezeController:
    """Freezes a taxonomy level's head (and disables it in the loss) once
    its EMA-smoothed validation accuracy is comfortably saturated, and
    unfreezes it again if accuracy later regresses -- keeps easy levels
    (e.g. kingdom) from continuing to consume gradient budget once solved."""

    def __init__(self, model, loss_fn, target=98.5, ema_decay=0.3, drop=3.0):
        self.model, self.loss_fn = model, loss_fn
        self.target, self.ema_decay, self.drop = target, ema_decay, drop
        self.ema = {i: 0.0 for i in range(N_LEVELS)}
        self.frozen = {i: False for i in range(N_LEVELS)}
        self.freeze_at = {}

    def _set(self, i, trainable):
        for p in self.model.hier_head[i].parameters():
            p.requires_grad_(trainable)
        self.loss_fn.level_active[i] = 1.0 if trainable else 0.0

    def update(self, accs, epoch):
        events = []
        for i, acc in enumerate(accs):
            self.ema[i] = acc if epoch == 0 else self.ema_decay * acc + (1 - self.ema_decay) * self.ema[i]
            if not self.frozen[i] and self.ema[i] >= self.target:
                self._set(i, False)
                self.frozen[i] = True
                self.freeze_at[i] = self.ema[i]
                events.append(f"FREEZE   {TAX_LEVELS[i]:<8} @ {self.ema[i]:.1f}%")
            elif self.frozen[i] and self.ema[i] < self.freeze_at.get(i, 100) - self.drop:
                self._set(i, True)
                self.frozen[i] = False
                events.append(f"UNFREEZE {TAX_LEVELS[i]:<8} @ {self.ema[i]:.1f}%")
        return events

    def status(self):
        return "[" + "".join("F" if self.frozen[i] else "." for i in range(N_LEVELS)) + "]"


class WeightGradMonitor:
    """
    Real-time layer-level weight and gradient statistics, printed every
    `every` optimizer steps:
      Layer group | ||W|| | ||G|| | G/W ratio | Status
      grad/weight ratio > 1   => possibly exploding
      grad/weight ratio < 1e-5 => possibly vanishing

    IMPORTANT: call `report()` right after `optimizer.zero_grad()`'s
    counterpart step (i.e. after unscale + clip, before zero_grad wipes
    .grad), or every reading will show "vanishing grad: 0.0000" regardless
    of what actually happened during backward.
    """

    def __init__(self, model, every=200):
        self.model = model
        self.every = every
        self.step = 0
        self._groups = self._build_groups()

    def _build_groups(self):
        return {
            "backbone (frozen)": [p for p in self.model.backbone.parameters() if not p.requires_grad],
            "backbone (trainable)": [p for p in self.model.backbone.parameters() if p.requires_grad],
            "projection": list(self.model.proj.parameters()),
            "geo_film": list(self.model.geo_film.parameters()),
            "geo_head_rough": list(self.model.geo_head_rough.parameters()),
            "geo_head_refined": list(self.model.geo_head_refined.parameters()),
            "hier_head[species]": list(self.model.hier_head[6].parameters()),
            "hier_head[genus]": list(self.model.hier_head[5].parameters()),
            "hier_head[family]": list(self.model.hier_head[4].parameters()),
            "hier_head[coarse]": [p for i in range(4) for p in self.model.hier_head[i].parameters()],
            "hier_head[aux_new]": [p for i in NEW_LEVEL_IDX for p in self.model.hier_head[i].parameters()],
        }

    @staticmethod
    def _norm(params):
        vals = [p.data.float().norm().item() for p in params if p.data is not None]
        return sum(vals) / len(vals) if vals else 0.0

    @staticmethod
    def _grad_norm(params):
        vals = [p.grad.float().norm().item() for p in params if p.grad is not None]
        return sum(vals) / len(vals) if vals else 0.0

    def report(self, epoch, step, loss_dict):
        self.step += 1
        if self.step % self.every != 0:
            return

        print(f"\n  +- Weight/Grad Monitor  Ep{epoch+1} Step{step} " + "-" * 35)
        print(f"  |  {'Group':<26} {'||W||':>8} {'||G||':>8} {'G/W':>8} {'Status'}")
        print(f"  |  {'-'*60}")

        for name, params in self._groups.items():
            active = [p for p in params if p.requires_grad]
            if not active:
                print(f"  |  {name:<26} {'(frozen)':>8}")
                continue
            w_n = self._norm(active)
            g_n = self._grad_norm(active)
            ratio = g_n / (w_n + 1e-8)
            if ratio > 1.0:
                status = "! EXPLODING grad"
            elif ratio < 1e-5:
                status = "! VANISHING grad"
            elif g_n == 0.0:
                status = ". no grad yet"
            else:
                status = "OK healthy"
            print(f"  |  {name:<26} {w_n:>8.3f} {g_n:>8.4f} {ratio:>8.2e}  {status}")

        print(f"  |  {'-'*60}")
        loss_line = "  |  Losses: " + "  ".join(f"{k}={v:.3f}" for k, v in loss_dict.items() if k != "total")
        print(loss_line)
        print(f"  |  Total={loss_dict.get('total',0):.4f}  "
              f"tpcl>=0={'OK' if loss_dict.get('tpcl',0) >= 0 else 'BUG'}")
        print(f"  +{'-'*67}")


def mixup_cutmix(imgs, sp_idx, n_sp, eps, alpha=0.2, cut_prob=0.5):
    """Applies mixup or cutmix (randomly chosen) on species labels only;
    the other taxonomy levels are trained on the unmixed hard labels."""
    B = imgs.size(0)
    perm = torch.randperm(B, device=imgs.device)
    lam = float(max(np.random.beta(alpha, alpha), 1 - np.random.beta(alpha, alpha)))
    if random.random() < cut_prob:
        H, W = imgs.shape[-2:]
        r = math.sqrt(1 - lam)
        cw, ch = int(W * r), int(H * r)
        cx, cy = random.randint(0, W), random.randint(0, H)
        x1, x2 = max(cx - cw // 2, 0), min(cx + cw // 2, W)
        y1, y2 = max(cy - ch // 2, 0), min(cy + ch // 2, H)
        mixed = imgs.clone()
        mixed[:, :, y1:y2, x1:x2] = imgs[perm][:, :, y1:y2, x1:x2]
        lam = 1 - (x2 - x1) * (y2 - y1) / (W * H)
    else:
        mixed = lam * imgs + (1 - lam) * imgs[perm]
    soft = (F.one_hot(sp_idx, n_sp).float() * lam + F.one_hot(sp_idx[perm], n_sp).float() * (1 - lam))
    soft = soft * (1 - eps) + eps / n_sp
    return mixed, soft


def haversine_km_torch(lat_p, lon_p, lat_g, lon_g):
    R = 6371.0
    p = math.pi / 180.0
    d1 = (lat_p - lat_g).abs() * p / 2
    d2 = (lon_p - lon_g).abs() * p / 2
    a = d1.sin() ** 2 + (lat_g * p).cos() * (lat_p * p).cos() * d2.sin() ** 2
    return 2 * R * a.clamp(0, 1).sqrt().asin()


def get_cw(epoch, ws=2, we=6):
    """Curriculum weight ramp for the TPCL/PI (prototype) losses -- they need
    the prototype bank to be at least partially populated before they're
    informative, so they're phased in rather than active from epoch 0."""
    if epoch < ws:
        return 0.0
    if epoch < we:
        return (epoch - ws) / (we - ws)
    return 1.0


def get_srp_w(epoch, ws=8, we=14):
    """SRP encodes a biological-range PRIOR over the geo head's predictions.
    Applying it from epoch 0 penalizes predictions that are still close to
    random init, purely because the model hasn't learned anything yet, not
    because the prediction is actually implausible. Starts later than the
    tpcl/inh curriculum so the geo head has real time to learn basic
    localization before being held to a range prior."""
    if epoch < ws:
        return 0.0
    if epoch < we:
        return (epoch - ws) / (we - ws)
    return 1.0


def dropout_schedule(epoch, total, base=0.1, peak=0.35, start_frac=0.5):
    """Ramps head dropout up in the back half of training to fight
    overfitting once the easy gains are exhausted."""
    se = int(total * start_frac)
    if epoch < se:
        return base
    return base + (peak - base) * min(1.0, (epoch - se) / max(1, total - se))
