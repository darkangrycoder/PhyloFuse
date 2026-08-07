# PhyloFuse

Hierarchical, geo-aware species classifier trained on a configurable subset
of **iNaturalist 2021**. Predicts 10 taxonomy levels simultaneously
(kingdom → phylum → class → order → family → genus → species →
supercategory → common name → specific epithet) and self-estimates image
location, refining that estimate with a learned per-species geographic
range prior.

This repo is a refactor of an original single-notebook Colab script into a
standard, importable Python package so the pipeline can be run, tested, and
extended outside of Colab.

## Pipeline

```
data_download.py   ->  download + checksum + extract iNat2021 (train_mini + val)
data_load.py        ->  JSON annotations -> DataFrames -> species sampling -> encoders -> splits
preprocess.py       ->  GeoCellizer, SpeciesRangePrior, Dataset/DataLoader, transforms
model.py             ->  ScalablePhyloFuse architecture (backbone + geo FiLM + hier. heads)
losses.py            ->  PhyloFuseLossV5 (hierarchical + contrastive + geo + SRP losses)
train_utils.py       ->  EMA teacher, per-level freeze controller, weight/grad monitor, mixup
checkpoint.py         ->  fault-tolerant checkpoint manager (resume-safe)
metrics.py            ->  per-level classification metrics
train.py               ->  main training entry point
evaluate.py            ->  final val/test metrics, curves, confusion matrices, ROC, best/worst classes
export.py              ->  packages a checkpoint for deployment (safetensors, calibration, geo index)
config.py             ->  all shared paths/constants/knobs
```

## Quickstart

```bash
pip install -r requirements.txt

# 1. Get the data (idempotent; safe to re-run)
python data_download.py --data-root ./data/inat2021

# 2. Pilot run: 500 species (default). For the full ~10k-species scale,
#    pass --n-species 0 to both data_load and train.
python train.py --epochs 40

# 3. Evaluate the best checkpoint
python evaluate.py --ckpt-dir ./checkpoints --out-dir ./checkpoints/eval

# 4. Package for deployment
python export.py --ckpt-dir ./checkpoints --out-dir ./deploy
```

`train.py` calls `data_load.build_dataset_bundle()` itself and caches the
resulting bundle (species selection, encoders, splits) to
`data/processed/dataset_bundle.pkl`, which `evaluate.py` and `export.py`
reuse via `data_load.load_bundle()` — you don't need to run `data_load.py`
as a separate step, though you can (`python data_load.py`) to just build
and cache the bundle without training.

## Configuration

Everything tunable lives in `config.py` and is overridable via environment
variables, e.g.:

```bash
export PHYLOFUSE_DATA_ROOT=/mnt/data/inat2021
export PHYLOFUSE_N_SPECIES=0        # 0 = full ~10k-species scale
export PHYLOFUSE_CKPT_DIR=/mnt/checkpoints
```

Model capacity (batch size, LR, backbone unfreeze depth) is auto-selected
by `ScaleConfig` from how many species/samples the run actually has
(`MICRO` / `SMALL` / `MEDIUM` / `LARGE` tiers) — no manual retuning needed
between a pilot run and the full dataset.

## Weights & Biases

Logging is opt-in (`python train.py --wandb`) and reads the API key from
the `WANDB_API_KEY` environment variable. **Never hardcode API keys in
source files** — if a key has ever been committed to version control,
treat it as compromised and rotate it.

```bash
export WANDB_API_KEY=your_key_here
python train.py --epochs 40 --wandb
```

## Notes on the refactor

- The original script assumed a single long-running Colab session with
  everything as notebook globals. This refactor makes each stage a
  function/CLI that reads/writes explicit artifacts on disk
  (`data/processed/dataset_bundle.pkl`, `checkpoints/*.pt`,
  `deploy/*`), so stages can be run independently, resumed, or replaced.
- Google Drive mounting / `google.colab` imports were replaced with a
  generic optional "mirror directory" (`--mirror-dir` / `PHYLOFUSE_DRIVE_CKPT_DIR`)
  that works with any second writable path (e.g. a mounted network drive).
- All model/loss/training logic is numerically unchanged from the original.
