"""
model.py
========
The PhyloFuse architecture: a timm backbone -> shared feature projection,
self-conditioned on a geo estimate via FiLM, feeding both a hierarchical set
of taxonomy classification heads and a two-stage (rough -> refined) geo-cell
head. A momentum prototype bank supports the contrastive taxonomy-aware loss
in losses.py.

    from model import ScalablePhyloFuse, PhyloProtoBank, build_model
"""
import timm
import torch
import torch.nn as nn
import torch.nn.functional as F

from config import BACKBONE_FEAT_DIM, BACKBONE_NAME, GEO_FOURIER_L


class GeoFourierFiLM(nn.Module):
    """Fourier-featurizes a normalized (lat, lon) estimate and uses it to
    FiLM-modulate the shared feature vector."""

    def __init__(self, feat_dim=1024, L=GEO_FOURIER_L):
        super().__init__()
        self.L = L
        self.in_dim = 2 * 2 * L  # 32
        self.mlp = nn.Sequential(
            nn.Linear(self.in_dim, 256), nn.GELU(),
            nn.Linear(256, feat_dim * 2))
        nn.init.zeros_(self.mlp[-1].weight)
        self.mlp[-1].bias.data.copy_(
            torch.cat([torch.ones(feat_dim), torch.zeros(feat_dim)]))
        self.ln = nn.LayerNorm(feat_dim)

    def fourier_encode(self, x):
        freqs = 2.0 ** torch.arange(self.L, device=x.device, dtype=x.dtype)
        x_exp = x.unsqueeze(-1) * freqs
        return torch.cat([x_exp.sin(), x_exp.cos()], dim=-1).flatten(1)

    def forward(self, feat, lat_lon_norm):
        lat_lon_norm = lat_lon_norm.to(dtype=feat.dtype)
        gb = self.mlp(self.fourier_encode(lat_lon_norm))
        D = feat.size(1)
        return self.ln(gb[:, :D] * feat + gb[:, D:])


class GeoCellHead(nn.Module):
    """Predicts a coarse geo-cell (classification) plus a residual offset
    within that cell (regression)."""

    def __init__(self, feat_dim, n_cells):
        super().__init__()
        self.trunk = nn.Sequential(nn.Linear(feat_dim, 512), nn.GELU(), nn.Dropout(0.2))
        self.cell_head = nn.Linear(512, n_cells)
        self.res_head = nn.Linear(512, 2)

    def forward(self, feat):
        h = self.trunk(feat)
        return self.cell_head(h), self.res_head(h)


class PhyloProtoBank(nn.Module):
    """Momentum-updated prototype bank (species / genus / family), used only
    by the training-time contrastive loss (TPCL) in losses.py. Not needed
    for plain inference."""

    def __init__(self, n_sp, n_genus, n_family, feat_dim, momentum=0.99):
        super().__init__()
        self.momentum = momentum
        self.register_buffer("species_protos", torch.zeros(n_sp, feat_dim))
        self.register_buffer("genus_protos", torch.zeros(n_genus, feat_dim))
        self.register_buffer("family_protos", torch.zeros(n_family, feat_dim))
        self.register_buffer("species_seen", torch.zeros(n_sp, dtype=torch.bool))
        self.register_buffer("genus_seen", torch.zeros(n_genus, dtype=torch.bool))
        self.register_buffer("family_seen", torch.zeros(n_family, dtype=torch.bool))

    @torch.no_grad()
    def update(self, feats, sp_idx, g_idx, f_idx):
        feats = feats.float()
        for buf, seen, idx in [(self.species_protos, self.species_seen, sp_idx),
                                (self.genus_protos, self.genus_seen, g_idx),
                                (self.family_protos, self.family_seen, f_idx)]:
            for i, f in zip(idx.tolist(), feats):
                if not seen[i]:
                    buf[i] = f
                    seen[i] = True
                else:
                    buf[i] = self.momentum * buf[i] + (1 - self.momentum) * f
                    buf[i] = F.normalize(buf[i].unsqueeze(0), dim=1).squeeze(0)


class ScalableHead(nn.Module):
    """A classification head whose capacity (hidden layer or not) is picked
    by ScaleConfig, so the same architecture scales from a 100-species pilot
    to the full ~10k-species run."""

    def __init__(self, feat_dim, n_classes, hidden_dim=None, dropout=0.1):
        super().__init__()
        self.drop = nn.Dropout(dropout)
        self.hidden_dim = hidden_dim
        if hidden_dim is None:
            self.net = nn.Linear(feat_dim, n_classes)
        else:
            self.fc1 = nn.Linear(feat_dim, hidden_dim)
            self.act = nn.GELU()
            self.net = nn.Linear(hidden_dim, n_classes)

    def set_dropout(self, p):
        self.drop.p = p

    def forward(self, x):
        x = self.drop(x)
        if self.hidden_dim is not None:
            x = self.act(self.fc1(x))
        return self.net(x)


class ScalablePhyloFuse(nn.Module):
    """
    Backbone -> shared projection -> self-estimated geo FiLM conditioning ->
    N hierarchical taxonomy heads + a refined geo-cell head.

    forward() returns:
      feat_norm    : L2-normalized shared feature (for the contrastive loss)
      logits_list  : list of N_LEVELS logit tensors, one per taxonomy level
      geo_rough    : (cell_logits, residual) from the backbone-only estimate
      geo_refined  : (cell_logits, residual) from the geo-conditioned feature
    """

    def __init__(self, n_cls_per_level, proto_bank, scale_cfg, cellizer,
                 backbone_name=BACKBONE_NAME, backbone_feat_dim=BACKBONE_FEAT_DIM,
                 grad_checkpoint=False):
        super().__init__()
        self.scale_cfg = scale_cfg
        cfg = scale_cfg.cfg
        feat_dim = cfg["feat_proj_dim"]
        head_hid = cfg["head_hidden"]

        self.backbone = timm.create_model(backbone_name, pretrained=True,
                                           num_classes=0, global_pool="avg")
        if grad_checkpoint and hasattr(self.backbone, "set_grad_checkpointing"):
            self.backbone.set_grad_checkpointing(True)
        self._freeze_backbone(cfg["unfreeze_stages"])

        self.proj = nn.Sequential(nn.Linear(backbone_feat_dim, feat_dim),
                                   nn.GELU(), nn.LayerNorm(feat_dim))
        self.geo_head_rough = GeoCellHead(feat_dim, cellizer.n_cells)
        self.geo_film = GeoFourierFiLM(feat_dim=feat_dim)
        self.geo_head_refined = GeoCellHead(feat_dim, cellizer.n_cells)
        self.proto_bank = proto_bank
        self.hier_head = nn.ModuleList([
            ScalableHead(feat_dim, n, hidden_dim=head_hid) for n in n_cls_per_level])
        self.feat_dim = feat_dim

        lat_c = torch.tensor([cellizer.cell_center(i)[0] for i in range(cellizer.n_cells)],
                              dtype=torch.float32)
        lon_c = torch.tensor([cellizer.cell_center(i)[1] for i in range(cellizer.n_cells)],
                              dtype=torch.float32)
        self.register_buffer("cell_lat_centers", lat_c)
        self.register_buffer("cell_lon_centers", lon_c)

    def _freeze_backbone(self, n_unfreeze):
        for p in self.backbone.parameters():
            p.requires_grad_(False)
        if n_unfreeze == 0:
            return
        for stage in list(self.backbone.stages)[-n_unfreeze:]:
            for p in stage.parameters():
                p.requires_grad_(True)
        if hasattr(self.backbone, "norm_pre"):
            for p in self.backbone.norm_pre.parameters():
                p.requires_grad_(True)

    def rescale(self, new_cfg):
        """Progressively unfreeze more backbone stages as the run scales up
        (e.g. pilot -> full dataset) without rebuilding the model."""
        print(f"  Rescaling {self.scale_cfg.tier_name} → {new_cfg.tier_name}")
        self._freeze_backbone(new_cfg.cfg["unfreeze_stages"])
        self.scale_cfg = new_cfg
        tp = sum(p.numel() for p in self.parameters() if p.requires_grad)
        print(f"  Trainable after rescale: {tp/1e6:.2f}M")

    def _soft_geo_estimate(self, cell_logits):
        probs = F.softmax(cell_logits.float(), dim=1)
        lat = (probs * self.cell_lat_centers).sum(1) / 90.0
        lon = (probs * self.cell_lon_centers).sum(1) / 180.0
        return torch.stack([lat, lon], dim=1)

    def forward(self, img, training=False, tax_labels=None):
        img_feat = self.proj(self.backbone(img))
        cell_rough, res_r = self.geo_head_rough(img_feat)
        geo_est = self._soft_geo_estimate(cell_rough).detach()
        feat = self.geo_film(img_feat, geo_est)
        feat_norm = F.normalize(feat, dim=1)

        if training and tax_labels is not None:
            self.proto_bank.update(feat_norm.detach(),
                                    tax_labels[:, 6], tax_labels[:, 5], tax_labels[:, 4])

        logits_list = [h(feat) for h in self.hier_head]
        cell_refined, res_f = self.geo_head_refined(feat)
        return dict(feat_norm=feat_norm, logits_list=logits_list,
                    geo_rough=(cell_rough, res_r), geo_refined=(cell_refined, res_f))


def build_model(n_classes_per_level, scale_cfg, cellizer, device,
                 backbone_name=BACKBONE_NAME, grad_checkpoint=False):
    """Factory: builds the prototype bank + model and moves both to device
    in channels_last memory format."""
    proto_bank = PhyloProtoBank(
        n_classes_per_level[6], n_classes_per_level[5], n_classes_per_level[4],
        scale_cfg.cfg["feat_proj_dim"],
    ).to(device)

    model = ScalablePhyloFuse(n_classes_per_level, proto_bank, scale_cfg, cellizer,
                               backbone_name=backbone_name, grad_checkpoint=grad_checkpoint).to(device)
    model = model.to(memory_format=torch.channels_last)

    total_p = sum(p.numel() for p in model.parameters())
    trainable_p = sum(p.numel() for p in model.parameters() if p.requires_grad)
    print(f"Total params    : {total_p/1e6:.1f}M")
    print(f"Trainable params: {trainable_p/1e6:.2f}M")

    return model, proto_bank
