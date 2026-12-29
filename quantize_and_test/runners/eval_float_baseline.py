import argparse
import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[2]
QUANTIZE_AND_TEST_ROOT = Path(__file__).resolve().parent.parent
DESIGN_AND_TRAIN_ROOT = REPO_ROOT / "design_and_train"
sys.path.insert(0, str(DESIGN_AND_TRAIN_ROOT))
sys.path.insert(0, str(REPO_ROOT))

import tensorflow as tf

from config.resolve import load_baseline_config
from dataset.dataset_generator import TfDatasetGenerator
from quantize_and_test.utils.tf_evaluation_loop import tf_evaluation_loop, paired_evaluation_loop
from quantize_and_test.utils.metrics import count_keras_parameters, flatbuffer_size_bytes
from quantize_and_test.utils.eval_log import (build_eval_log, build_keras_eval_log, write_eval_log,)
from utils.training import set_global_seed, DEFAULT_SEED

# Parse arguments ======================================================================================================
parser = argparse.ArgumentParser()
parser.add_argument("--baseline", required=True)
parser.add_argument("--dataset", required=True)
parser.add_argument("--hpid",  required=True)
parser.add_argument("--split", required=True)

parser.add_argument("--seed", type=int, default=DEFAULT_SEED)
args = parser.parse_args()

baseline        = args.baseline
dataset         = args.dataset
hpid            = args.hpid
split           = args.split
set_global_seed(int(args.seed))

# Load training configuration ==========================================================================================
cfg         = load_baseline_config(baseline, dataset, hpid, split=split)
train_cfg   = cfg.train_cfg

# Build paths ==========================================================================================================
data_root   = (REPO_ROOT / cfg.data_root.lstrip("/"))
train_root  = (REPO_ROOT / cfg.train_root.strip("/"))

fp32_model_path     = (train_root / dataset / hpid / "saved_model")

model_stem          = train_cfg['train_id']+baseline+hpid
log_file            = (QUANTIZE_AND_TEST_ROOT / 'logs_int' / 'baselines' / baseline / quantization / f"{model_stem}_{split}.txt")

# Build dataset ========================================================================================================
motion_dataset  = TfDatasetGenerator(cfg.data_info, data_root, cfg.data_prefix, cfg.pipeline)
tf_dataset      = tf.data.Dataset.from_generator(   motion_dataset.gen,
                                                    output_signature = motion_dataset.output_signature()
                                                )
tf_dataset_test = (tf_dataset.batch(1).prefetch(tf.data.AUTOTUNE))

# Load models ==========================================================================================================

tf_model = tf.keras.models.load_model(fp32_model_path, compile=False)

# Run Keras evaluation =================================================================================================
tf_mpjpe_stats, tf_pmpjpe_stats, tf_mae_stats   = tf_evaluation_loop(tf_model, tf_dataset_test)
n_params                                        = count_keras_parameters(tf_model)

# Produce evaluation logs ==============================================================================================
log = build_keras_eval_log(
    baseline=baseline,
    dataset=f"{dataset}_{split}",
    hyperp_train_id=hpid,
    train_id=train_cfg["train_id"],
    model_id=model_id,
    fp32_model_path=fp32_model_path,
    n_keypoints=len(cfg.keypoints_involved),
    n_params=n_params,
    tf_mpjpe_stats=tf_mpjpe_stats,
    tf_pmpjpe_stats=tf_pmpjpe_stats,
    tf_mae_stats=tf_mae_stats,
)

write_eval_log(log_file, log)
print(f"Wrote log to {log_file}")