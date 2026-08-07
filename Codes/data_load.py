"""
data_load.py
============
Turns the raw iNaturalist 2021 JSON annotation files into:
  1. pandas DataFrames (one row per image/annotation)
  2. a sampled subset of species (SampleConfig controls pilot vs full scale)
  3. per-taxonomy-level label encoders (string -> int)
  4. train / val / test record lists ready for preprocess.py's Dataset

Nothing here touches images or PyTorch -- this module is pure data wrangling
so it can be unit-tested and run on a CPU-only machine.

Usage:
    python data_load.py                       # build + cache to PROCESSED_DIR
    python data_load.py --n-species 0          # full scale (~10k species)

As a library:
    from data_load import load_annotations, build_dataset_bundle
    bundle = build_dataset_bundle()
    bundle.train_records, bundle.val_records, bundle.test_records
"""
import argparse
import json
import os
import pickle
import random
from collections import Counter, defaultdict
from dataclasses import dataclass, field
from pathlib import Path
from typing import Dict, List

import pandas as pd

from config import DATA_ROOT, PROCESSED_DIR, SampleConfig, TAX_LEVELS


# ────────────────────────────────────────────────────────────
# 1. Load raw annotation JSON
# ────────────────────────────────────────────────────────────
def load_annotations(data_root: str = DATA_ROOT):
    with open(os.path.join(data_root, "train_mini.json")) as f:
        train_data = json.load(f)
    with open(os.path.join(data_root, "val.json")) as f:
        val_data = json.load(f)

    cat_lookup = {c["id"]: c for c in train_data["categories"]}

    print(f"train_mini — images:{len(train_data['images']):,}  "
          f"annotations:{len(train_data['annotations']):,}  "
          f"categories:{len(train_data['categories']):,}")
    print(f"val        — images:{len(val_data['images']):,}  "
          f"annotations:{len(val_data['annotations']):,}  "
          f"categories:{len(val_data['categories']):,}")
    return train_data, val_data, cat_lookup


# ────────────────────────────────────────────────────────────
# 2. Build DataFrames
# ────────────────────────────────────────────────────────────
def build_df(data: dict, cat_lookup: dict, split: str) -> pd.DataFrame:
    img_map = {i["id"]: i for i in data["images"]}
    rows = []
    for ann in data["annotations"]:
        img = img_map[ann["image_id"]]
        cat = cat_lookup[ann["category_id"]]
        rows.append({
            "split": split, "category_id": ann["category_id"],
            "file_name": img["file_name"],
            "latitude": img.get("latitude"),
            "longitude": img.get("longitude"),
            "kingdom": cat["kingdom"], "phylum": cat["phylum"],
            "class": cat["class"], "order": cat["order"],
            "family": cat["family"], "genus": cat["genus"],
            "name": cat["name"],
            "supercategory": cat.get("supercategory", "Unknown"),
            "common_name": cat.get("common_name") or cat["name"],
            "specific_epithet": cat.get("specific_epithet")
            or (cat["name"].split()[-1] if " " in cat["name"] else cat["name"]),
        })
    return pd.DataFrame(rows)


# ────────────────────────────────────────────────────────────
# 3. Species sampling (pilot vs full scale) + label encoders
# ────────────────────────────────────────────────────────────
def _cat_field(cat: dict, lvl: str):
    """Same fallback logic as build_df, applied directly to a raw category
    dict (used when encoders are built straight from cat_lookup)."""
    if lvl == "supercategory":
        return cat.get("supercategory", "Unknown")
    if lvl == "common_name":
        return cat.get("common_name") or cat["name"]
    if lvl == "specific_epithet":
        return cat.get("specific_epithet") or (
            cat["name"].split()[-1] if " " in cat["name"] else cat["name"])
    return cat[lvl]


def select_species(df_train: pd.DataFrame, cfg: SampleConfig = SampleConfig):
    counts = df_train["category_id"].value_counts()
    eligible = counts[counts >= 1].index.tolist()
    selected = (sorted(eligible) if cfg.N_SPECIES == 0
                else sorted(random.Random(cfg.SEED).sample(eligible, min(cfg.N_SPECIES, len(eligible)))))
    species_enc = {cid: i for i, cid in enumerate(selected)}
    return selected, species_enc


def build_encoders(selected: List[int], cat_lookup: dict) -> Dict[str, Dict]:
    sets = {lvl: set() for lvl in TAX_LEVELS if lvl != "name"}
    for cid in selected:
        cat = cat_lookup[cid]
        for lvl in sets:
            sets[lvl].add(_cat_field(cat, lvl))
    return {lvl: {v: i for i, v in enumerate(sorted(s))} for lvl, s in sets.items()}


def classes_per_level(selected: List[int], encoders: Dict[str, Dict]) -> List[int]:
    return [
        len(encoders.get(lvl, {"x": 0})) if lvl != "name" else len(selected)
        for lvl in TAX_LEVELS
    ]


# ────────────────────────────────────────────────────────────
# 4. Percentage-based TRAIN / VAL / TEST split
# ────────────────────────────────────────────────────────────
def make_splits(df_train: pd.DataFrame, df_val: pd.DataFrame,
                 selected_set: set, cfg: SampleConfig = SampleConfig):
    """
    TRAIN and TEST: carved out of train_mini's rows for each selected
    species, by percentage of that species' own available count, with a
    seeded per-species shuffle so the split is reproducible and
    non-overlapping (no image is ever in both TRAIN and TEST).

    VAL: a percentage of val.json's rows for each selected species, from
    the separate validation file -- this never touches train_mini.
    """
    rng = random.Random(cfg.SEED)
    df_train_sel = df_train[df_train["category_id"].isin(selected_set)]
    df_val_sel = df_val[df_val["category_id"].isin(selected_set)]

    train_rows, test_rows = [], []
    short_train_species = 0
    for cid, group in df_train_sel.groupby("category_id"):
        idx = list(group.index)
        rng.shuffle(idx)
        n = len(idx)
        n_train = round(n * cfg.TRAIN_PCT_OF_TRAINFILE)
        n_test = round(n * cfg.TEST_PCT_OF_TRAINFILE)
        if n_train + n_test > n:  # rounding guard -- never overlap
            n_test = n - n_train
        train_rows.extend(idx[:n_train])
        test_rows.extend(idx[n_train:n_train + n_test])
        if n < 50:
            short_train_species += 1

    val_rows = []
    short_val_species = 0
    for cid, group in df_val_sel.groupby("category_id"):
        idx = list(group.index)
        rng.shuffle(idx)
        n = len(idx)
        n_val = round(n * cfg.VAL_PCT_OF_VALFILE)
        val_rows.extend(idx[:n_val])
        if n < 10:
            short_val_species += 1

    df_tr = df_train_sel.loc[train_rows]
    df_te = df_train_sel.loc[test_rows]
    df_va = df_val_sel.loc[val_rows]

    print(f"Split sizes  : train={len(df_tr):,}  test={len(df_te):,}  val={len(df_va):,}")
    print(f"Avg per class: train={len(df_tr)/len(selected_set):.1f}  "
          f"test={len(df_te)/len(selected_set):.1f}  val={len(df_va)/len(selected_set):.1f}")
    if short_train_species:
        print(f"  Note: {short_train_species} species had fewer than 50 train_mini images.")
    if short_val_species:
        print(f"  Note: {short_val_species} species had fewer than 10 val.json images "
              f"(val.json is naturally ~10/class, not 50).")
    return df_tr, df_va, df_te


def build_records(df: pd.DataFrame, selected_set: set, species_enc: dict,
                   encoders: dict, cat_lookup: dict, data_root: str) -> List[dict]:
    recs = []
    for _, row in df[df["category_id"].isin(selected_set)].iterrows():
        cid = row["category_id"]
        cat = cat_lookup[cid]
        lat = row["latitude"] if pd.notna(row.get("latitude")) else None
        lon = row["longitude"] if pd.notna(row.get("longitude")) else None
        recs.append({
            "file_name": os.path.join(data_root, row["file_name"]),
            "category_id": cid,
            "species_idx": species_enc[cid],
            "genus_idx": encoders["genus"][cat["genus"]],
            "family_idx": encoders["family"][cat["family"]],
            "kingdom_idx": encoders["kingdom"][cat["kingdom"]],
            "phylum_idx": encoders["phylum"][cat["phylum"]],
            "class_idx": encoders["class"][cat["class"]],
            "order_idx": encoders["order"][cat["order"]],
            "supercategory_idx": encoders["supercategory"][_cat_field(cat, "supercategory")],
            "common_name_idx": encoders["common_name"][_cat_field(cat, "common_name")],
            "specific_epithet_idx": encoders["specific_epithet"][_cat_field(cat, "specific_epithet")],
            "lat": lat, "lon": lon, "has_geo": lat is not None,
        })
    return recs


def build_sp_mappings(selected, species_enc, encoders, cat_lookup):
    """species_idx -> {genus, family, order, class, phylum, kingdom} idx, used
    by the loss (TPCL weighting) and by evaluation/export label decoding."""
    import torch

    n_sp = len(selected)
    sp2g = torch.zeros(n_sp, dtype=torch.long)
    sp2f = torch.zeros(n_sp, dtype=torch.long)
    sp2o = torch.zeros(n_sp, dtype=torch.long)
    sp2c = torch.zeros(n_sp, dtype=torch.long)
    sp2p = torch.zeros(n_sp, dtype=torch.long)
    sp2k = torch.zeros(n_sp, dtype=torch.long)

    gfc = defaultdict(Counter)
    for cid in selected:
        gfc[cat_lookup[cid]["genus"]][cat_lookup[cid]["family"]] += 1
    ambig = {g: fc.most_common(1)[0][0] for g, fc in gfc.items() if len(fc) > 1}
    if ambig:
        print(f"  Resolved {len(ambig)} ambiguous genus→family mappings.")

    for cid in selected:
        si = species_enc[cid]
        cat = cat_lookup[cid]
        fam = ambig.get(cat["genus"], cat["family"])
        sp2g[si] = encoders["genus"][cat["genus"]]
        sp2f[si] = encoders["family"][fam]
        sp2o[si] = encoders["order"][cat["order"]]
        sp2c[si] = encoders["class"][cat["class"]]
        sp2p[si] = encoders["phylum"][cat["phylum"]]
        sp2k[si] = encoders["kingdom"][cat["kingdom"]]
    return sp2g, sp2f, sp2o, sp2c, sp2p, sp2k


# ────────────────────────────────────────────────────────────
# 5. End-to-end bundle + on-disk caching
# ────────────────────────────────────────────────────────────
@dataclass
class DatasetBundle:
    selected: List[int]
    species_enc: Dict[int, int]
    encoders: Dict[str, Dict]
    n_classes_per_level: List[int]
    cat_lookup: dict
    train_records: List[dict]
    val_records: List[dict]
    test_records: List[dict]


def build_dataset_bundle(data_root: str = DATA_ROOT, cfg: SampleConfig = SampleConfig) -> DatasetBundle:
    train_data, val_data, cat_lookup = load_annotations(data_root)
    df_train = build_df(train_data, cat_lookup, "train_mini")
    df_val = build_df(val_data, cat_lookup, "val")
    print(f"df_train: {df_train.shape}   df_val: {df_val.shape}")

    selected, species_enc = select_species(df_train, cfg)
    selected_set = set(selected)
    encoders = build_encoders(selected, cat_lookup)
    n_cls_per_level = classes_per_level(selected, encoders)

    print(f"Selected species: {len(selected):,}")
    for lvl, n in zip(TAX_LEVELS, n_cls_per_level):
        print(f"  {lvl:<10}: {n:>6,}")

    df_tr, df_va, df_te = make_splits(df_train, df_val, selected_set, cfg)

    train_records = build_records(df_tr, selected_set, species_enc, encoders, cat_lookup, data_root)
    val_records = build_records(df_va, selected_set, species_enc, encoders, cat_lookup, data_root)
    test_records = build_records(df_te, selected_set, species_enc, encoders, cat_lookup, data_root)

    tr_geo = sum(1 for r in train_records if r["has_geo"])
    va_geo = sum(1 for r in val_records if r["has_geo"])
    print(f"Train: {len(train_records):,}  GPS:{tr_geo:,} ({100*tr_geo/max(len(train_records),1):.1f}%)")
    print(f"Val  : {len(val_records):,}  GPS:{va_geo:,} ({100*va_geo/max(len(val_records),1):.1f}%)")

    return DatasetBundle(
        selected=selected, species_enc=species_enc, encoders=encoders,
        n_classes_per_level=n_cls_per_level, cat_lookup=cat_lookup,
        train_records=train_records, val_records=val_records, test_records=test_records,
    )


def save_bundle(bundle: DatasetBundle, out_dir: str = PROCESSED_DIR):
    Path(out_dir).mkdir(parents=True, exist_ok=True)
    with open(Path(out_dir) / "dataset_bundle.pkl", "wb") as f:
        pickle.dump(bundle, f)
    print(f"Saved dataset bundle -> {Path(out_dir) / 'dataset_bundle.pkl'}")


def load_bundle(in_dir: str = PROCESSED_DIR) -> DatasetBundle:
    with open(Path(in_dir) / "dataset_bundle.pkl", "rb") as f:
        return pickle.load(f)


def main():
    parser = argparse.ArgumentParser(description="Build the iNat2021 dataset bundle")
    parser.add_argument("--data-root", default=DATA_ROOT)
    parser.add_argument("--n-species", type=int, default=SampleConfig.N_SPECIES,
                         help="0 = full scale (~10k species)")
    parser.add_argument("--out-dir", default=PROCESSED_DIR)
    args = parser.parse_args()

    SampleConfig.N_SPECIES = args.n_species
    bundle = build_dataset_bundle(args.data_root, SampleConfig)
    save_bundle(bundle, args.out_dir)


if __name__ == "__main__":
    main()
