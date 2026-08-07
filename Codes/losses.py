"""
losses.py
=========
PhyloFuseLossV5: the combined training objective --
  - hierarchical label-smoothed CE on species (HLS)
  - weighted multi-level CE on the other 9 taxonomy levels (ML)
  - class-balanced focal loss on species (CB-Focal), for long-tail classes
  - taxonomy-weighted prototypical contrastive loss (TPCL)
  - parent-inheritance prototype-alignment loss (PI)
  - two-stage geo-cell loss (rough + refined)
  - Species Range Prior (SRP) loss: penalizes geo predictions that fall far
    outside a species' known geographic range, with a bounded penalty so an
    early, still-random prediction can never dominate the gradient.
"""
import math

import torch
import torch.nn as nn
import torch.nn.functional as F

from config import N_LEVELS


def build_tpcl_W(sp2genus: torch.Tensor, sp2family: torch.Tensor, n_sp: int) -> torch.Tensor:
    """Pairwise species-similarity weight matrix used by the taxonomy-aware
    contrastive loss: same genus / same family pairs get a softer target
    than unrelated species."""
    print(f"  Building TPCL W ({n_sp}x{n_sp}) ...", end=" ", flush=True)
    g = sp2genus.unsqueeze(0).expand(n_sp, n_sp)
    f = sp2family.unsqueeze(0).expand(n_sp, n_sp)
    same_genus = (g == g.t())
    same_family = (f == f.t())
    W = torch.ones(n_sp, n_sp)
    W[same_family & ~same_genus] = 0.6
    W[same_genus] = 0.3
    W.fill_diagonal_(1.0)
    print(f"done.  same_genus:{(W==0.3).sum().item():,}  "
          f"same_family:{(W==0.6).sum().item():,}  hard:{(W==1.0).sum().item()-n_sp:,}")
    return W


class GeoCellLoss(nn.Module):
    """Cross-entropy on the predicted geo-cell + smooth-L1 on the residual
    offset within that cell, masked to samples that actually have GPS."""

    def forward(self, geo_rough, geo_refined, cell_gt, res_gt, valid_mask):
        if valid_mask.sum() < 1:
            return geo_rough[0].sum() * 0.0, geo_rough[0].sum() * 0.0

        def _one(cell_logits, res_pred):
            ce = F.cross_entropy(cell_logits, cell_gt.to(cell_logits.device), reduction="none")
            rL = F.smooth_l1_loss(res_pred, res_gt.to(res_pred.device, res_pred.dtype),
                                   reduction="none").mean(1)
            per = ce + 0.5 * rL
            vm = valid_mask.to(per.device)
            return (per * vm).sum() / vm.sum()

        return _one(*geo_rough), _one(*geo_refined)


class PhyloFuseLossV5(nn.Module):
    def __init__(self, n_cls_per_level, sp2genus, sp2family, sp2order,
                 sp2class, sp2phylum, sp2kingdom, W,
                 srp_centroids, srp_radii,
                 lm_ml=0.4, lm_foc=0.5, lm_tpcl=0.3, lm_inh=0.1, lm_geo=0.5, lm_srp=0.2,
                 tau=0.07, eps=0.05, w_kingdom=0.15, w_phylum=0.10):
        super().__init__()
        self.lm_ml, self.lm_foc = lm_ml, lm_foc
        self.lm_tpcl, self.lm_inh = lm_tpcl, lm_inh
        self.lm_geo, self.lm_srp = lm_geo, lm_srp
        self.tau, self.eps_hls = tau, eps
        self.w_kingdom, self.w_phylum = w_kingdom, w_phylum
        self.n_cls = n_cls_per_level
        n_sp = n_cls_per_level[6]
        for name, t in [("sp2genus", sp2genus), ("sp2family", sp2family),
                        ("sp2order", sp2order), ("sp2class", sp2class),
                        ("sp2phylum", sp2phylum), ("sp2kingdom", sp2kingdom), ("W", W)]:
            self.register_buffer(name, t)
        self.register_buffer("srp_centroids", srp_centroids[:n_sp])  # (n_sp, 2) lat/lon deg
        self.register_buffer("srp_radii", srp_radii[:n_sp])          # (n_sp,)   km
        self.register_buffer("cb_weights", torch.ones(n_sp))
        self.register_buffer("level_active", torch.ones(N_LEVELS))
        self.geo_loss_fn = GeoCellLoss()

    def update_class_counts(self, counts: torch.Tensor):
        """Sets class-balanced focal-loss weights from per-species sample counts."""
        w = 1.0 / counts.float().clamp(min=1).sqrt()
        self.cb_weights = (w / w.sum() * len(counts)).to(self.cb_weights.device)

    def _hls_ce(self, logits, targets):
        B, C = logits.shape
        smooth = (F.one_hot(targets, C).to(logits.dtype) * (1 - self.eps_hls) + self.eps_hls / C)
        return -(smooth * F.log_softmax(logits, dim=1)).sum(1).mean()

    def _hls_ce_soft(self, logits, soft):
        return -(soft.to(logits.dtype) * F.log_softmax(logits, dim=1)).sum(1).mean()

    def _cb_focal(self, logits, targets, gamma=2.0):
        lp = F.log_softmax(logits, dim=1)
        pt = lp.exp().gather(1, targets.unsqueeze(1)).squeeze(1)
        w = self.cb_weights[targets].to(lp.dtype)
        return (-w * (1 - pt) ** gamma * lp.gather(1, targets.unsqueeze(1)).squeeze(1)).mean()

    def _tpcl(self, feat_norm, sp_idx, proto_bank):
        sp_p = F.normalize(proto_bank.species_protos.to(feat_norm.dtype), dim=1)
        seen = proto_bank.species_seen
        if not seen.any():
            return feat_norm.sum() * 0.0
        sims = feat_norm @ sp_p.t() / self.tau
        W_dev = self.W.to(feat_norm.dtype)
        loss, n = feat_norm.sum() * 0.0, 0
        for i, yi in enumerate(sp_idx.tolist()):
            if not seen[yi]:
                continue
            loss = loss + torch.logsumexp(sims[i] + W_dev[yi].log(), dim=0) - sims[i, yi]
            n += 1
        return loss / max(n, 1)

    def _pi_loss(self, proto_bank, feat_norm):
        sp_p = F.normalize(proto_bank.species_protos.to(feat_norm.dtype), dim=1)
        g_p = F.normalize(proto_bank.genus_protos[self.sp2genus].detach().to(feat_norm.dtype), dim=1)
        seen = proto_bank.species_seen
        if not seen.any():
            return sp_p.sum() * 0.0
        cos = (sp_p[seen] * g_p[seen]).sum(1)
        return (1.0 - cos).mean()

    def _srp_loss(self, out, geo_t, tax_labels, model):
        """
        Species Range Prior loss: penalizes geo predictions that fall far
        outside the species' known range.

        Uses a BOUNDED soft penalty -- zero inside the range, quadratic just
        outside it, then capped -- rather than an uncapped
        F.relu(norm_dist-1)**2. Early in training the geo heads are close to
        random init, so predicted lat/lon can land thousands of km from a
        tight-range species' centroid; squaring an uncapped distance that
        large produces huge, mostly-meaningless loss spikes that outweigh
        the real classification/geo learning signal on those steps. Capping
        the penalty's growth keeps the prior informative without ever
        letting it dominate a step.
        """
        CLAMP_EXCESS = 5.0  # caps per-sample penalty at 5.0**2 = 25
        cl_f, res_f = out["geo_refined"]
        valid = geo_t["valid"]
        if valid.sum() < 1:
            return cl_f.sum() * 0.0

        probs = F.softmax(cl_f.float(), dim=1)
        lat_raw = (probs * model.cell_lat_centers).sum(1) + res_f[:, 0].float() * 5.0
        lon_raw = (probs * model.cell_lon_centers).sum(1) + res_f[:, 1].float() * 10.0

        sp_idx = tax_labels[:, 6]
        centroids = self.srp_centroids[sp_idx]
        radii = self.srp_radii[sp_idx]

        R = 6371.0
        p = math.pi / 180.0
        dlat = (lat_raw - centroids[:, 0]) * p / 2
        dlon = (lon_raw - centroids[:, 1]) * p / 2
        lat1 = centroids[:, 0] * p
        lat2 = lat_raw * p
        a = dlat.sin() ** 2 + lat1.cos() * lat2.cos() * dlon.sin() ** 2
        dist = 2 * R * a.clamp(0, 1).sqrt().asin()

        norm_dist = dist / radii.clamp(min=1.0)
        excess = F.relu(norm_dist - 1.0).clamp(max=CLAMP_EXCESS)
        penalty = excess ** 2
        vm = valid.to(penalty.device)
        return (penalty * vm).sum() / vm.sum()

    def forward(self, out, tax_labels, geo_t, proto_bank, model,
                tpcl_w=1.0, inh_w=1.0, srp_w=1.0, mixup_soft=None):
        fn, ll = out["feat_norm"], out["logits_list"]
        sp = tax_labels[:, 6]

        l_hls = (self._hls_ce_soft(ll[6], mixup_soft["species"])
                 if mixup_soft else self._hls_ce(ll[6], sp))

        # The original 6 coarse levels (indices 0-5) keep their exact
        # original weights. The 3 new levels (7=supercategory, 8=common_name,
        # 9=specific_epithet) get plain weighted CE, folded into l_ml, the
        # same treatment kingdom/phylum get -- no privileged HLS/focal/TPCL/
        # SRP handling reserved for species. supercategory is coarse-grained
        # (like phylum/class) -> low weight. common_name and
        # specific_epithet are nearly 1:1 with species -> weighted like
        # genus, the finest of the original auxiliary levels.
        level_weights = {
            0: self.w_kingdom, 1: self.w_phylum, 2: 0.15, 3: 0.20, 4: 0.25, 5: 0.30,
            7: 0.12,  # supercategory (coarse, like phylum)
            8: 0.30,  # common_name (fine, like genus)
            9: 0.30,  # specific_epithet (fine, like genus)
        }
        l_ml = sum(level_weights[i] * F.cross_entropy(ll[i], tax_labels[:, i]) * self.level_active[i]
                   for i in level_weights)

        l_foc = self._cb_focal(ll[6], sp)
        l_tpcl = self._tpcl(fn, sp, proto_bank)
        l_pi = self._pi_loss(proto_bank, fn)

        l_gr, l_gf = self.geo_loss_fn(out["geo_rough"], out["geo_refined"],
                                       geo_t["cell"], geo_t["res"], geo_t["valid"])
        l_geo = 0.3 * l_gr + 0.7 * l_gf
        l_srp = self._srp_loss(out, geo_t, tax_labels, model)

        total = (l_hls + self.lm_ml * l_ml + self.lm_foc * l_foc
                 + tpcl_w * self.lm_tpcl * l_tpcl + inh_w * self.lm_inh * l_pi
                 + self.lm_geo * l_geo + srp_w * self.lm_srp * l_srp)

        return total, dict(total=total.item(), hls_ce=l_hls.item(), ml_ce=l_ml.item(),
                            cb_focal=l_foc.item(), tpcl=l_tpcl.item(), pi=l_pi.item(),
                            geo_rough=l_gr.item(), geo_refined=l_gf.item(), srp=l_srp.item())


def build_loss(n_classes_per_level, sp2g, sp2f, sp2o, sp2c, sp2p, sp2k,
               W_fixed, srp_centroids, srp_radii, train_records, device):
    """Factory: builds the loss module and initializes its class-balanced
    focal weights from the training set's species counts."""
    criterion = PhyloFuseLossV5(
        n_classes_per_level, sp2g.to(device), sp2f.to(device), sp2o.to(device),
        sp2c.to(device), sp2p.to(device), sp2k.to(device),
        W_fixed.to(device), srp_centroids, srp_radii,
    ).to(device)

    counts_t = torch.zeros(n_classes_per_level[6])
    for r in train_records:
        counts_t[r["species_idx"]] += 1
    criterion.update_class_counts(counts_t)
    print(f"CB-Focal counts — min:{int(counts_t.min())}  max:{int(counts_t.max())}  "
          f"mean:{counts_t.mean():.1f}")
    return criterion
