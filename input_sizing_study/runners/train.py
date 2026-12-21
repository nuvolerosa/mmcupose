#!/usr/bin/env python3
from __future__ import annotations

import argparse
import gc
import os
import sys
import time

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "../"))
sys.path.insert(0, ROOT)
REPO_ROOT = os.path.abspath(os.path.join(ROOT, ".."))
if REPO_ROOT not in sys.path:
    sys.path.insert(0, REPO_ROOT)

import tensorflow as tf

# Avoid TF grabbing the full GPU / retaining graphs across study layouts.
for _gpu in tf.config.list_physical_devices("GPU"):
    try:
        tf.config.experimental.set_memory_growth(_gpu, True)
    except RuntimeError:
        pass

from config.resolve import feature_indices, load_mmcupose_config
from dataset.dataset_generator import TfDatasetGenerator
from dataset.index_shuffle import make_index_shuffled_dataset
from models.dynamic.cases import cases
from design_and_train.utils.checkpoints import restore_checkpoints, save_training_checkpoint
from design_and_train.utils.progress import TrainingProgress
from design_and_train.utils.training import (DEFAULT_SEED, select_features, make_train_step, set_global_seed,)

# Parse arguments ============================================================================================================
parser = argparse.ArgumentParser()
parser.add_argument("--tb", choices=["tcn", "srnn"], required=True)
parser.add_argument("--case", type=str, required=True)
parser.add_argument("--study", type=str, required=True)
parser.add_argument("--data_spec", type=str, required=True)
parser.add_argument("--channels", type=str, required=True)
parser.add_argument("--dataset", type=str, default="mars")
parser.add_argument("--hpid", type=str, default="_set_A")
parser.add_argument("--seed", type=int, default=DEFAULT_SEED)

args        = parser.parse_args()
tb          = args.tb
case        = args.case
study_name  = args.study
data_spec   = args.data_spec
channels    = args.channels
dataset     = args.dataset
hpid        = args.hpid
seed        = int(args.seed)
set_global_seed(seed)

# load config =================================================================================================================
cfg         = load_mmcupose_config(dataset, hpid, split="train", data_spec=data_spec)
train_cfg   = cfg.train_cfg
hp_cfg      = cfg.hyperp_train_cfg
loss_name   = hp_cfg["loss_function"].upper()
loss_unit   = "m" if hp_cfg["loss_function"] == "mae" else "m2"
njoint      = len(cfg.keypoints_involved)

ablation_case   = cases(case)
feat_idxs       = feature_indices(channels)
in_channels     = len(feat_idxs)

# define paths ================================================================================================================
work_dir    = os.getcwd()

study_dir   = "reference" if study_name == "reference" else f"{study_name}_ablation"
train_root  = (work_dir + cfg.train_root + study_dir + "/" + case + "/" + tb + "/" + dataset + "/" + hpid + "/" + f"{data_spec}_{channels}")
data_root   = work_dir + cfg.data_root

checkpoints_path    = train_root + "/checkpoints/"
saved_model_path    = train_root + "/saved_model/"
log_file            = train_root + "/training_history.txt"

os.makedirs(os.path.dirname(log_file), exist_ok=True)
os.makedirs(checkpoints_path, exist_ok=True)
os.makedirs(os.path.dirname(saved_model_path), exist_ok=True)

progress = TrainingProgress(
    model               = f"{case}/{tb} | {study_name} | {data_spec}_{channels}",
    dataset             = dataset,
    hpid                = hpid,
    num_frames          = cfg.num_frames,
    point_cloud_size    = cfg.point_cloud_size,
    hyperparameters     = hp_cfg,
    seed                = seed,
    log_file            = log_file,
)

# Build the dataset ==========================================================================================================
motion_dataset      = TfDatasetGenerator(cfg.data_info, data_root, cfg.data_prefix, cfg.pipeline)
output_signature    = motion_dataset.output_signature()
tf_dataset_train    = None
progress.dataset_ready(len(motion_dataset))

# Build the model ============================================================================================================
optimizer   = tf.keras.optimizers.AdamW(learning_rate=hp_cfg["lr"], weight_decay=hp_cfg["weight_decay"],)
dummy_input = tf.zeros((1, cfg.num_frames, cfg.point_cloud_size, in_channels), dtype=tf.float32)
if tb == "tcn":
    from models.dynamic.mmmesh_TCN import MmMeshPredictorTF
    model = MmMeshPredictorTF(
        _base   = ablation_case["base"],
        _global = ablation_case["global"],
        _anchor = ablation_case["anchor"],
        _fusion = ablation_case["fusion"],
        _att    = ablation_case["att"],
        _rnn    = ablation_case["rnn"],
        _njoint = njoint,
        _loss   = hp_cfg["loss_function"],
    )
    _ = model(dummy_input)
elif tb == "srnn":
    from models.dynamic.mmmesh_SRNN import MmMeshPredictorTF
    model = MmMeshPredictorTF(
        _base   = ablation_case["base"],
        _global = ablation_case["global"],
        _anchor = ablation_case["anchor"],
        _fusion = ablation_case["fusion"],
        _att    = ablation_case["att"],
        _rnn    = ablation_case["rnn"],
        _njoint = njoint,
        _loss   = hp_cfg["loss_function"],
    )
    _ = model(dummy_input)
else:
    raise ValueError(f"Unknown tb {tb!r}; expected 'tcn' or 'srnn'")
model.summary()

# Restore or create checkpoints ==============================================================================================
progress.message(f"Restoring training state: {checkpoints_path}")
ckpt_state  = restore_checkpoints(model, optimizer,  checkpoints_path, log_file=log_file,)
epoch_ckpt  = ckpt_state.epoch_ckpt
ckpt        = ckpt_state.checkpoint
progress.resumed(ckpt_state.initial_epoch, train_cfg)

# Train ======================================================================================================================
if ckpt_state.initial_epoch >= train_cfg["max_epochs"]:
    print(f"--- Training: skipped (already reached max_epochs={train_cfg['max_epochs']})")
else:
    train_step  = make_train_step()
    chunk_step  = 0
    for epoch in range(ckpt_state.initial_epoch, train_cfg["max_epochs"]):
        chunk_step = chunk_step + 1
        progress.epoch_started(epoch)
        t_i                 = time.time()
        loss                = None
        tf_dataset_train    = make_index_shuffled_dataset(
            motion_dataset, output_signature, hp_cfg["batch_size"], seed, epoch
        )
        for batch in tf_dataset_train:
            batch   = select_features(batch, feat_idxs)
            loss    = train_step(batch, model, optimizer)
        t_f         = time.time()
        log_line    = (
            f"Epoch {epoch} || Time : {t_f - t_i:4g} sec || "
            f"Last-batch {loss_name}: {float(loss):5g} {loss_unit}"
        )
        with open(log_file, "a") as f:
            f.write(log_line + "\n")
        progress.epoch_completed(t_f - t_i, float(loss))
        epoch_ckpt.assign(epoch + 1)
        if (epoch_ckpt.numpy() % train_cfg["ckpt_freq"] == 0) or (epoch_ckpt.numpy() == train_cfg["max_epochs"]):
            progress.message(f"Saving checkpoint at epoch {int(epoch_ckpt.numpy())}: {checkpoints_path}")
            save_training_checkpoint(ckpt, checkpoints_path, int(epoch_ckpt.numpy()))
            progress.message("Checkpoint saved.")
        if chunk_step == train_cfg["chunck_size"]:
            break

# Save the model ==============================================================================================================
if ckpt_state.initial_epoch < train_cfg["max_epochs"] or not os.path.isfile(os.path.join(saved_model_path, "saved_model.pb")):
    progress.message(f"Saving SavedModel: {saved_model_path}")
    model.save(saved_model_path)
    progress.message("SavedModel saved.")
else:
    progress.message("Keeping existing SavedModel: training is already complete.")
progress.finished(int(epoch_ckpt.numpy()))

# Release this layout before building the next (avoids host/GPU OOM across the sweep)============================================
del model, optimizer, motion_dataset, tf_dataset_train
del ckpt_state, epoch_ckpt, ckpt
gc.collect()
tf.keras.backend.clear_session()
