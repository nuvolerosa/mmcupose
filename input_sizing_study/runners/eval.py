#!/usr/bin/env python3
from __future__ import annotations

import argparse
import os
import sys
from pathlib import Path

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "../"))
sys.path.insert(0, ROOT)
REPO_ROOT = os.path.abspath(os.path.join(ROOT, ".."))
if REPO_ROOT not in sys.path:
    sys.path.insert(0, REPO_ROOT)

import numpy as np
import tensorflow as tf

from config.resolve import feature_indices, load_mmcupose_config
from dataset.dataset_generator import TfDatasetGenerator
from design_and_train.utils.training import DEFAULT_SEED, set_global_seed
from quantize_and_test.utils.eval_log import build_eval_log, write_eval_log
from quantize_and_test.utils.metrics import count_keras_parameters, flatbuffer_size_bytes
from quantize_and_test.utils.tf_evaluation_loop import paired_evaluation_loop
from utils.build import build_model

STUDY_ROOT = Path(ROOT)

# parse arguments ============================================================================================================
parser = argparse.ArgumentParser()
parser.add_argument("--tb", choices=["tcn", "srnn"], required=True)
parser.add_argument("--case", type=str, required=True)
parser.add_argument("--study", choices=["reference", "time_frames", "point_clouds", "features"], required=True)
parser.add_argument("--data_spec", type=str, required=True)
parser.add_argument("--channels", type=str, required=True)
parser.add_argument("--dataset", type=str, default="mars")
parser.add_argument("--hpid", type=str, default="_set_A")
parser.add_argument("--split", type=str, default="test")
parser.add_argument("--seed", type=int, default=DEFAULT_SEED)

args        = parser.parse_args()
tb          = args.tb
case        = args.case
study_name  = args.study
data_spec   = args.data_spec
feature     = args.channels
dataset     = args.dataset
hpid        = args.hpid
split       = args.split
seed        = int(args.seed)
set_global_seed(seed)

study_dir   = "reference" if study_name == "reference" else f"{study_name}_ablation"
work_dir    = os.getcwd()

# Evaluate the single layout selected by the Bash runner.
# load cfg =====================================================================================================================
feat_idxs   = feature_indices(feature)
in_channels = len(feat_idxs)

cfg         = load_mmcupose_config(dataset, hpid, split=split, data_spec=data_spec)
train_cfg   = cfg.train_cfg

# build paths ================================================================================================================
run_root    = (work_dir + cfg.train_root + study_dir + "/" + case + "/" + tb + "/" + dataset + "/" + hpid + "/" + f"{data_spec}_{feature}")
data_root   = work_dir + cfg.data_root

fp32_model_path     = Path(run_root) / "saved_model"
quant_model_path    = Path(run_root) / "saved_model.tflite"
logs_path           = Path(run_root) / f"eval_{split}.txt"
rep_data_path       = STUDY_ROOT / "rep_datasets" / f"{dataset}_{data_spec}_{feature}.npy"

# build dataset ==============================================================================================================
motion_dataset  = TfDatasetGenerator( cfg.data_info, data_root, cfg.data_prefix, cfg.pipeline )
tf_dataset      = tf.data.Dataset.from_generator( motion_dataset.gen, output_signature=motion_dataset.output_signature(),)
tf_dataset_test = tf_dataset.batch(1).prefetch(tf.data.AUTOTUNE)

# import model ===============================================================================================================
tf_model = tf.keras.models.load_model(fp32_model_path, compile=False)

# build static model (reuse tf_model for weight copy — no second disk load) ==================================================
njoint          = len(cfg.keypoints_involved)
static_model    = build_model( case, tb, full_model=tf_model, njoint=njoint, num_frames=cfg.num_frames,
                            point_cloud_size=cfg.point_cloud_size, in_channels=in_channels,)

rep_data_inputs = np.load(rep_data_path, allow_pickle=True)

def representative_data_gen():
    for input_tensor in rep_data_inputs:
        yield [input_tensor]

# quantize ====================================================================================================================
converter                                       = tf.lite.TFLiteConverter.from_keras_model(static_model)
converter.experimental_new_converter            = True
converter._experimental_lower_tensor_list_ops   = False
converter.optimizations                         = [tf.lite.Optimize.DEFAULT]
converter.target_spec.supported_ops             = [tf.lite.OpsSet.TFLITE_BUILTINS_INT8]
converter.inference_input_type                  = tf.int8
converter.inference_output_type                 = tf.int8
converter.representative_dataset                = representative_data_gen

converter.allow_custom_ops                          = True
converter.experimental_enable_resource_variables    = True

tflite_quant_model = converter.convert()

# save
quant_model_path.parent.mkdir(parents=True, exist_ok=True)
quant_model_path.write_bytes(tflite_quant_model)
# allocate for inference
interpreter = tf.lite.Interpreter(model_content=tflite_quant_model)
interpreter.allocate_tensors()

# evaluating ==================================================================================================================
tf_stats, tfl_stats                                 = paired_evaluation_loop(tf_model, interpreter, tf_dataset_test, feat_idxs)
tf_mpjpe_stats, tf_pmpjpe_stats, tf_mae_stats       = tf_stats
tfl_mpjpe_stats, tfl_pmpjpe_stats, tfl_mae_stats    = tfl_stats

n_params            = count_keras_parameters(tf_model)
flatbuffer_bytes    = flatbuffer_size_bytes(quant_model_path)

# build evaluation log ========================================================================================================
log = build_eval_log(
    baseline            = case,
    dataset             = f"{dataset}_{split}",
    hyperp_train_id     = hpid,
    train_id            = train_cfg["train_id"],
    model_id            = tb,
    data_spec           = data_spec,
    feature             = feature,
    fp32_model_path     = fp32_model_path,
    quant_model_path    = quant_model_path,
    n_keypoints         = len(cfg.keypoints_involved),
    n_params            = n_params,
    flatbuffer_bytes    = flatbuffer_bytes,
    tf_mpjpe_stats      = tf_mpjpe_stats,
    tf_pmpjpe_stats     = tf_pmpjpe_stats,
    tf_mae_stats        = tf_mae_stats,
    tfl_mpjpe_stats     = tfl_mpjpe_stats,
    tfl_pmpjpe_stats    = tfl_pmpjpe_stats,
    tfl_mae_stats       = tfl_mae_stats,
    interpreter         = interpreter,
)
write_eval_log(logs_path, log)
print(f"Wrote log to {logs_path}")
