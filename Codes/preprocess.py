"""
preprocess.py
==============
Everything between "I have record dicts" and "I have batches ready for the
model": geo-cell indexing, the species geographic range prior, image
augmentation/transforms, and the Dataset/DataLoader.

As a library:
    from preprocess import GeoCellizer, SpeciesRangePrior, build_dataloaders

    cellizer  = GeoCellizer(n_lat=18, n_lon=36)
    geo_prior = SpeciesRangePrior(bundle.train_records, len(bundle.selected))
    loaders   = build_dataloaders(bundle, cellizer)
"""
import math
import os
from collections import defaultdict
from dataclasses import dataclass

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
import torchvision.transforms as T
from PIL import Image as PILImage
from torch.utils.data import DataLoader, Dataset

from config import DEVICE, GEO_N_LAT, GEO_N_LON, IMG_SIZE, ScaleConfig


# ────────────────────────────────────────────────────────────
# Geo-cell indexing
# ────────────────────────────────────────────────────────────
class GeoCellizer:
    """Buckets the globe into an n_lat x n_lon grid of coarse geo-cells."""

    def __init__(self, n_lat: int = GEO_N_LAT, n_lon: int = GEO_N_LON):
        self.n_lat, self.n_lon = n_lat, n_lon
        self.lat_edges = np.linspace(-90, 90, n_lat + 1)
        self.lon_edges = np.linspace(-180, 180, n_lon + 1)

    @property
    def n_cells(self):
        return self.n_lat * self.n_lon

    def cell_of(self, lat, lon):
        li = int(np.clip(np.digitize([lat], self.lat_edges)[0] - 1, 0, self.n_lat - 1))
        lj = int(np.clip(np.digitize([lon], self.lon_edges)[0] - 1, 0, self.n_lon - 1))
        return li * self.n_lon + lj

    def cell_center(self, idx):
        li, lj = idx // self.n_lon, idx % self.n_lon
        return ((self.lat_edges[li] + self.lat_edges[li + 1]) / 2,
                (self.lon_edges[lj] + self.lon_edges[lj + 1]) / 2)


# ────────────────────────────────────────────────────────────
# Species Geographic Range Prior (SRP)
# ────────────────────────────────────────────────────────────
class SpeciesRangePrior:
    """
    Each species has a characteristic geographic range that can be learned
    purely from training observations. At inference, once the model
    predicts a species, we know where that species is typically found --
    that knowledge refines the raw geo prediction.

    Built from TRAINING data only (zero val/test leakage):
      centroid[sp]  : mean (lat, lon)          -- where the species is centred
      radius_km[sp] : 1-sigma spread in km      -- how widely it ranges

    Refine step at inference:
      1. Model predicts species s and raw (lat_raw, lon_raw)
      2. Range prior gives centroid (lat_c, lon_c) and radius r_km
      3. Blend weight w = sigmoid-like, higher when farther outside range
      4. Final prediction: (1-w)*raw + w*centroid
    """
    R_EARTH = 6371.0

    def __init__(self, train_records, n_species):
        by_sp = defaultdict(list)
        for r in train_records:
            if r["has_geo"]:
                by_sp[r["species_idx"]].append((r["lat"], r["lon"]))

        self.centroid = {}
        self.radius_km = {}
        self.n_obs = {}

        for sp, pts in by_sp.items():
            pts_arr = np.array(pts)
            c = pts_arr.mean(axis=0)
            dists = [self._haversine(c[0], c[1], p[0], p[1]) for p in pts]
            self.centroid[sp] = c
            self.radius_km[sp] = float(np.std(dists)) + 1.0  # +1 avoids zero
            self.n_obs[sp] = len(pts)

        self.global_centroid = (
            (np.mean([v[0] for v in self.centroid.values()]),
             np.mean([v[1] for v in self.centroid.values()]))
            if self.centroid else (0.0, 0.0)
        )
        self.global_radius = 3000.0  # km fallback for unknown species

        print(f"  SRP built for {len(self.centroid):,} / {n_species:,} species")
        if self.radius_km:
            radii = list(self.radius_km.values())
            print(f"  Range radius — min:{min(radii):.0f} km  "
                  f"median:{np.median(radii):.0f} km  max:{max(radii):.0f} km")

    @staticmethod
    def _haversine(lat1, lon1, lat2, lon2):
        R = 6371.0
        p = math.pi / 180.0
        dlat = (lat2 - lat1) * p
        dlon = (lon2 - lon1) * p
        a = math.sin(dlat / 2) ** 2 + math.cos(lat1 * p) * math.cos(lat2 * p) * math.sin(dlon / 2) ** 2
        return 2 * R * math.asin(math.sqrt(max(0, min(1, a))))

    def get(self, sp_idx):
        c = self.centroid.get(sp_idx, np.array(self.global_centroid))
        r = self.radius_km.get(sp_idx, self.global_radius)
        return c, r

    def refine(self, sp_idx, pred_lat, pred_lon):
        """Adaptive blend: pull pred toward centroid, weighted by how far the
        prediction already is from the species' known range."""
        c, r_km = self.get(sp_idx)
        dist = self._haversine(c[0], c[1], pred_lat, pred_lon)
        w = 0.6 / (1.0 + math.exp(-(dist - r_km) / max(r_km, 1)))
        lat_out = (1 - w) * pred_lat + w * c[0]
        lon_out = (1 - w) * pred_lon + w * c[1]
        return lat_out, lon_out, w

    def in_range(self, sp_idx, pred_lat, pred_lon, multiplier=2.0):
        """True when prediction is within multiplier x radius of centroid."""
        c, r_km = self.get(sp_idx)
        dist = self._haversine(c[0], c[1], pred_lat, pred_lon)
        return dist <= multiplier * r_km

    def srp_tensor(self, n_species, device="cpu"):
        """
        Returns (n_species, 2) centroid tensor and (n_species,) radius
        tensor, covering EVERY species index 0..n_species-1.

        IMPORTANT: size these tensors by the true species count, not by
        `max(self.centroid.keys()) + 1`. A species with zero geo-tagged
        images that happens to have a higher index than that max would sit
        outside the tensor's bounds -- indexing it on CUDA doesn't raise an
        error the way it would on CPU, it silently reads garbage memory,
        which can propagate NaNs through the entire model. Every index
        0..n_species-1 is explicitly filled below, so there's no possible
        out-of-bounds read.
        """
        global_c = torch.tensor(self.global_centroid, dtype=torch.float32)
        t = global_c.unsqueeze(0).repeat(n_species, 1)
        r = torch.full((n_species,), self.global_radius, dtype=torch.float32)
        for sp, c in self.centroid.items():
            if sp < n_species:
                t[sp] = torch.tensor([c[0], c[1]], dtype=torch.float32)
                r[sp] = self.radius_km[sp]
        return t.to(device), r.to(device)


# ────────────────────────────────────────────────────────────
# Dataset / DataLoader
# ────────────────────────────────────────────────────────────
class iNatDataset(Dataset):
    def __init__(self, records, cellizer: GeoCellizer, augment: bool = True, img_size: int = IMG_SIZE):
        self.records, self.cellizer = records, cellizer
        norm = T.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225])
        if augment:
            self.tfm = T.Compose([
                T.RandomResizedCrop(img_size, scale=(0.55, 1.0)),
                T.RandomHorizontalFlip(),
                T.ColorJitter(brightness=0.3, contrast=0.3, saturation=0.2, hue=0.05),
                T.RandomGrayscale(p=0.05),
                T.RandomAffine(degrees=15, translate=(0.1, 0.1)),
                T.ToTensor(), norm,
            ])
        else:
            self.tfm = T.Compose([
                T.Resize(img_size + 32), T.CenterCrop(img_size),
                T.ToTensor(), norm,
            ])

    def __len__(self):
        return len(self.records)

    def __getitem__(self, idx):
        rec = self.records[idx]
        img = PILImage.open(rec["file_name"]).convert("RGB")
        img_t = self.tfm(img)
        tax = torch.tensor([
            rec["kingdom_idx"], rec["phylum_idx"], rec["class_idx"],
            rec["order_idx"], rec["family_idx"], rec["genus_idx"],
            rec["species_idx"],
            rec["supercategory_idx"], rec["common_name_idx"], rec["specific_epithet_idx"],
        ], dtype=torch.long)

        if rec["has_geo"]:
            cell = self.cellizer.cell_of(rec["lat"], rec["lon"])
            lc, bc = self.cellizer.cell_center(cell)
            res = torch.tensor([(rec["lat"] - lc) / 5.0, (rec["lon"] - bc) / 10.0], dtype=torch.float32)
            geo = dict(cell=cell, res=res, valid=1.0, lat=float(rec["lat"]), lon=float(rec["lon"]))
        else:
            geo = dict(cell=0, res=torch.zeros(2), valid=0.0, lat=0.0, lon=0.0)

        return img_t, tax, geo


def geo_collate(batch):
    imgs = torch.stack([b[0] for b in batch])
    tax = torch.stack([b[1] for b in batch])
    geo = dict(
        cell=torch.tensor([b[2]["cell"] for b in batch], dtype=torch.long),
        res=torch.stack([b[2]["res"] for b in batch]),
        valid=torch.tensor([b[2]["valid"] for b in batch], dtype=torch.float32),
        lat=torch.tensor([b[2]["lat"] for b in batch], dtype=torch.float32),
        lon=torch.tensor([b[2]["lon"] for b in batch], dtype=torch.float32),
    )
    return imgs, tax, geo


@dataclass
class DataLoaders:
    train: DataLoader
    val: DataLoader
    test: DataLoader
    scale_cfg: ScaleConfig
    batch_size: int


def build_dataloaders(bundle, cellizer: GeoCellizer, img_size: int = IMG_SIZE,
                       num_workers: int = None) -> DataLoaders:
    scale_cfg = ScaleConfig(len(bundle.selected), len(bundle.train_records))
    scale_cfg.report()

    batch = scale_cfg.cfg["batch"]
    workers = num_workers if num_workers is not None else min(8, os.cpu_count() or 4)

    train_ds = iNatDataset(bundle.train_records, cellizer, augment=True, img_size=img_size)
    val_ds = iNatDataset(bundle.val_records, cellizer, augment=False, img_size=img_size)
    test_ds = iNatDataset(bundle.test_records, cellizer, augment=False, img_size=img_size)

    train_loader = DataLoader(train_ds, batch_size=batch, shuffle=True, num_workers=workers,
                               pin_memory=True, drop_last=True, collate_fn=geo_collate,
                               persistent_workers=workers > 0, prefetch_factor=2 if workers > 0 else None)
    val_loader = DataLoader(val_ds, batch_size=batch, shuffle=False, num_workers=workers,
                             pin_memory=True, collate_fn=geo_collate,
                             persistent_workers=workers > 0, prefetch_factor=2 if workers > 0 else None)
    test_loader = DataLoader(test_ds, batch_size=batch, shuffle=False, num_workers=workers,
                              pin_memory=True, collate_fn=geo_collate,
                              persistent_workers=workers > 0, prefetch_factor=2 if workers > 0 else None)

    print(f"\nTrain: {len(train_ds):,} samples | {len(train_loader)} batches | batch={batch}")
    print(f"Val  : {len(val_ds):,} samples | {len(val_loader)} batches")
    print(f"Test : {len(test_ds):,} samples | {len(test_loader)} batches  "
          f"(held out from train_mini, never seen during training)")

    return DataLoaders(train=train_loader, val=val_loader, test=test_loader,
                        scale_cfg=scale_cfg, batch_size=batch)


def build_geo_prior_tensors(bundle, cellizer: GeoCellizer, device=DEVICE):
    """Builds the SpeciesRangePrior and its dense (n_species, 2)/(n_species,)
    centroid/radius tensors used by the SRP loss term."""
    geo_prior = SpeciesRangePrior(bundle.train_records, len(bundle.selected))
    n_species_total = len(bundle.selected)
    srp_centroids, srp_radii = geo_prior.srp_tensor(n_species_total, device=device)

    assert srp_centroids.shape[0] == n_species_total
    assert srp_radii.shape[0] == n_species_total
    assert torch.isfinite(srp_centroids).all(), "SRP centroid tensor contains NaN/Inf at init"
    assert torch.isfinite(srp_radii).all(), "SRP radius tensor contains NaN/Inf at init"

    n_with_geo = len(geo_prior.centroid)
    print(f"SRP coverage: {n_with_geo:,} / {n_species_total:,} species have "
          f"geo-tagged training images (rest use the global fallback prior).")
    return geo_prior, srp_centroids, srp_radii
