import argparse
import sys
from pathlib import Path

REPO_ROOT               = Path(__file__).resolve().parents[2]
QUANTIZE_AND_TEST_ROOT  = Path(__file__).resolve().parent.parent
DESIGN_AND_TRAIN_ROOT   = REPO_ROOT / "design_and_train"
sys.path.insert(0, str(DESIGN_AND_TRAIN_ROOT))
sys.path.insert(0, str(REPO_ROOT))

import tensorflow as tf

from config.resolve import load_mmcupose_config
from dataset.dataset_generator import TfDatasetGenerator
from quantize_and_test.utils.eval_log import build_eval_log, write_eval_log
from quantize_and_test.utils.tf_evaluation_loop import paired_evaluation_loop
from quantize_and_test.utils.metrics import count_keras_parameters, flatbuffer_size_bytes
from utils.training import set_global_seed, DEFAULT_SEED

# Parse arguments ======================================================================================================
parser  = argparse.ArgumentParser()
parser.add_argument("--tb", type=str, required=True, choices=["tcn"])
parser.add_argument("--case", type=str, required=True, choices=["GF_woa_1tb"])
parser.add_argument("--dataset", type=str)
parser.add_argument("--data_spec", type=str)
parser.add_argument("--channels", default="xyzrdi")
parser.add_argument("--hpid", type=str)
parser.add_argument("--quantization", type=str)
parser.add_argument("--split", type=str)
parser.add_argument("--seed", type=int, default=DEFAULT_SEED, help="RNG seed for reproducibility")

args            = parser.parse_args()
tb              = args.tb
case            = args.case
dataset         = args.dataset
data_spec       = args.data_spec
channels        = args.channels
feat_idxs       = tuple("xyzrdi".index(channel) for channel in channels)
hpid            = args.hpid
split           = args.split
quantization    = args.quantization
seed            = int(args.seed)
set_global_seed(seed)

# Load training configuration ==========================================================================================
cfg         = load_mmcupose_config(dataset, hpid, split=split, data_spec=data_spec)
train_cfg   = cfg.train_cfg

# Build paths ==========================================================================================================
data_root   = (REPO_ROOT / cfg.data_root.lstrip("/"))
train_root  = (REPO_ROOT / cfg.train_root.strip("/"))

fp32_model_path = (train_root / case / tb / dataset / hpid / f"{data_spec}_{channels}" / "saved_model")

# e.g. mmcupose_e300_f16p64_int8_GF_woa_1tb_tcn_set_B
model_stem  = (
    f"{train_cfg['train_id'].rstrip('_')}_{data_spec}_{channels}_{quantization}_{case}_{tb}{hpid}"
)
quant_model_path    = (QUANTIZE_AND_TEST_ROOT / "quant_models" / "mmcupose" / quantization / case / f"{model_stem}.tflite")
log_file            = (QUANTIZE_AND_TEST_ROOT / "logs_int" / "mmcupose" / quantization / case / f"{model_stem}_{split}.txt")

print(f"*** Evaluating {case}/{tb} on {dataset}{hpid} (split={split}, {cfg.data_info}) ***")

# Build dataset ========================================================================================================
motion_dataset  = TfDatasetGenerator(cfg.data_info, data_root, cfg.data_prefix, cfg.pipeline)
tf_dataset      = tf.data.Dataset.from_generator(
    motion_dataset.gen,
    output_signature=motion_dataset.output_signature(),
)
tf_dataset_test = tf_dataset.batch(1).prefetch(tf.data.AUTOTUNE)

# Load models ==========================================================================================================
tf_model    = tf.keras.models.load_model(fp32_model_path, compile=False)
interpreter = tf.lite.Interpreter(model_path=str(quant_model_path))
interpreter.allocate_tensors()

# Evaluate models ======================================================================================================
tf_stats, tfl_stats = paired_evaluation_loop(tf_model, interpreter, tf_dataset_test, feat_idxs)
tf_mpjpe_stats, tf_pmpjpe_stats, tf_mae_stats    = tf_stats
tfl_mpjpe_stats, tfl_pmpjpe_stats, tfl_mae_stats = tfl_stats

# Count total parameters and measure flatbuffer size
n_params            = count_keras_parameters(tf_model)
flatbuffer_bytes    = flatbuffer_size_bytes(quant_model_path)

# Write evaluation log =================================================================================================
log = build_eval_log(
    baseline=case,
    dataset=f"{dataset}_{split}",
    hyperp_train_id=hpid,
    train_id=train_cfg["train_id"],
    model_id=tb,
    fp32_model_path=fp32_model_path,
    quant_model_path=quant_model_path,
    n_keypoints=len(cfg.keypoints_involved),
    n_params=n_params,
    flatbuffer_bytes=flatbuffer_bytes,
    tf_mpjpe_stats=tf_mpjpe_stats,
    tf_pmpjpe_stats=tf_pmpjpe_stats,
    tf_mae_stats=tf_mae_stats,
    tfl_mpjpe_stats=tfl_mpjpe_stats,
    tfl_pmpjpe_stats=tfl_pmpjpe_stats,
    tfl_mae_stats=tfl_mae_stats,
    interpreter=interpreter,
    data_spec=data_spec,
)
write_eval_log(log_file, log)
print(f"Wrote log to {log_file}")
