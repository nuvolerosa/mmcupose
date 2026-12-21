#!/usr/bin/env python3
from __future__ import annotations

import argparse
import os
import sys
from pathlib import Path

STUDY_ROOT  = Path(__file__).resolve().parents[1]
REPO_ROOT   = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(STUDY_ROOT))
sys.path.insert(0, str(REPO_ROOT))

import numpy as np

from config.resolve import feature_indices, load_dataset_config
from dataset.dataset_generator import TfDatasetGenerator
from design_and_train.utils.training import DEFAULT_SEED, set_global_seed

# parse arguments =====================================================================================================
parser = argparse.ArgumentParser(description=__doc__)
parser.add_argument("--dataset", type=str)
parser.add_argument("--data_spec", type=str)
parser.add_argument("--split", choices=["train", "val", "test"], required=True)
parser.add_argument("--channels", type=str, default="xyzrdi")
parser.add_argument("--max_samples", type=int, default=500)
parser.add_argument("--seed", type=int, default=DEFAULT_SEED)
args = parser.parse_args()

dataset     = args.dataset
split       = args.split
seed        = int(args.seed)
data_spec   = args.data_spec
channels    = args.channels
set_global_seed(seed)

# load configuration ==================================================================================================
feat_idxs   = feature_indices(channels)
data_cfg    = load_dataset_config(dataset, split=split, data_spec=data_spec)

# set paths ===========================================================================================================
work_dir        = Path(os.getcwd())
data_root       = str(work_dir / data_cfg.data_root.lstrip("/"))
rep_data_dir    = STUDY_ROOT / "rep_datasets"
out_path        = rep_data_dir / f"{dataset}_{data_spec}_{channels}.npy"

rep_data_dir.mkdir(parents=True, exist_ok=True)

# create dataset ======================================================================================================
motion_dataset      = TfDatasetGenerator(data_cfg.data_info, data_root, data_cfg.data_prefix, data_cfg.pipeline)
# Select indices before preprocessing; only selected windows are loaded.
num_windows = len(motion_dataset)
num_samples = num_windows if args.max_samples is None else min(args.max_samples, num_windows)
indices     = np.random.default_rng(seed).choice(num_windows, size=num_samples, replace=False)

# Keep the existing [samples, 1, frames, points, channels] calibration layout.
rep_data = []
for index in indices:
    sample  = motion_dataset.tf_getitem(int(index))
    inputs  = sample["pcd_frames"].astype("float32")
    inputs  = np.take(inputs, feat_idxs, axis=-1)
    rep_data.append(inputs[np.newaxis, ...])
np.save(out_path, rep_data, allow_pickle=True)
print(f"Saved {num_samples} calibration samples from split={split} to {out_path}", flush=True)
