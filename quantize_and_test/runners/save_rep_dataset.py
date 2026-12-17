from __future__ import annotations

import argparse
import os
import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[2]
DESIGN_AND_TRAIN_ROOT = REPO_ROOT / "design_and_train"
QUANTIZE_AND_TEST_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(DESIGN_AND_TRAIN_ROOT))
sys.path.insert(0, str(REPO_ROOT))

import numpy as np

from config.resolve import load_dataset_config
from dataset.dataset_generator import TfDatasetGenerator
from utils.training import set_global_seed, DEFAULT_SEED

# parse arguments ======================================================================================================
parser = argparse.ArgumentParser(description=__doc__)
parser.add_argument("--dataset", type=str)
parser.add_argument("--data_spec", type=str)
parser.add_argument("--channels", default="xyzrdi")
parser.add_argument("--split", choices=["train", "val", "test", "seen", "unseen"], required=True)
parser.add_argument("--max_samples", type=int, default=500)
parser.add_argument("--seed", type=int, default=DEFAULT_SEED)
args = parser.parse_args()

dataset     = args.dataset
data_spec   = args.data_spec
split       = args.split
channels    = args.channels.strip().lower()
seed        = int(args.seed)
set_global_seed(seed)

# Select feature channels from the pipeline's xyzrdi input layout.
feat_idxs = tuple("xyzrdi".index(channel) for channel in channels)

# load configuration ===================================================================================================
data_cfg    = load_dataset_config(dataset, split=split, data_spec=data_spec)

# set paths ============================================================================================================
work_dir        = Path(os.getcwd())
data_root       = str(work_dir / data_cfg.data_root.lstrip("/"))
rep_data_dir    = QUANTIZE_AND_TEST_ROOT / "rep_datasets"
out_path        = rep_data_dir / f"{dataset}_{data_spec}_{channels}.npy"

rep_data_dir.mkdir(parents=True, exist_ok=True)

# create dataset =======================================================================================================
motion_dataset      = TfDatasetGenerator(data_cfg.data_info, data_root, data_cfg.data_prefix, data_cfg.pipeline)
# Select indices first so only the requested windows are preprocessed.
num_windows = len(motion_dataset)
num_samples = num_windows if args.max_samples is None else min(args.max_samples, num_windows)
indices     = np.random.default_rng(seed).choice(num_windows, size=num_samples, replace=False)

# Preserve the calibration layout: [samples, 1, frames, points, channels].
rep_data = []
for index in indices:
    sample = motion_dataset.tf_getitem(int(index))
    inputs = sample["pcd_frames"].astype("float32")
    inputs = np.take(inputs, feat_idxs, axis=-1)
    rep_data.append(inputs[np.newaxis, ...])
np.save(out_path, rep_data, allow_pickle=True)
print(f"Saved {num_samples} calibration samples from split={split} to {out_path}", flush=True)
