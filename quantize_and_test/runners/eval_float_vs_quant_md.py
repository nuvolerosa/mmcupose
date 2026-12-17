import argparse
import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[2]
QUANTIZE_AND_TEST_ROOT = Path(__file__).resolve().parent.parent
DESIGN_AND_TRAIN_ROOT = REPO_ROOT / "design_and_train"
sys.path.insert(0, str(DESIGN_AND_TRAIN_ROOT))
sys.path.insert(0, str(REPO_ROOT))

import tensorflow as tf

from design_and_train.config.resolve import load_md_config
from dataset.dataset_generator import TfDatasetGenerator
from quantize_and_test.utils.eval_log import build_eval_log, write_eval_log
from quantize_and_test.utils.tf_evaluation_loop import paired_evaluation_loop
from quantize_and_test.utils.metrics import count_keras_parameters, flatbuffer_size_bytes
from utils.training import set_global_seed, DEFAULT_SEED

# Parse arguments ======================================================================================================

parser = argparse.ArgumentParser()
parser.add_argument("--tb", type=str, required=True)
parser.add_argument("--case", type=str, required=True)
parser.add_argument("--dataset", type=str, required=True)
parser.add_argument("--hpid", type=str, default="_set_A")
parser.add_argument("--quantization", type=str, choices=["int8", "int8xint16", "dynamic"], default="int8")
parser.add_argument("--split", type=str, default="test")
parser.add_argument("--seed", type=int, default=DEFAULT_SEED)

args            = parser.parse_args()
tb              = args.tb
case            = args.case
dataset         = args.dataset
hpid            = args.hpid
quantization    = args.quantization
split           = args.split
set_global_seed(int(args.seed))

# Configs ==============================================================================================================
cfg         = load_md_config(dataset, hpid, split=split)
train_cfg   = cfg.train_cfg

# Path / file names ====================================================================================================
data_root       = (REPO_ROOT / cfg.data_root.lstrip("/"))
train_root      = (REPO_ROOT / cfg.train_root.strip("/"))

fp32_model_path = (train_root / case / tb / dataset / hpid / "saved_model" )

# Include tb so lstm/tcn/srnn do not overwrite the same flatbuffer / log.
model_stem      = f"{train_cfg['train_id']}{case}_{tb}{hpid}"
log_file        = (QUANTIZE_AND_TEST_ROOT / 'logs_int' / 'model_design' / quantization / f"{model_stem}_{split}.txt")
quant_model_path = ( QUANTIZE_AND_TEST_ROOT / 'quant_models' / 'model_design' / quantization / case / f'{model_stem}.tflite' )

# Dataset ==============================================================================================================

motion_dataset = TfDatasetGenerator(cfg.data_info, data_root, cfg.data_prefix, cfg.pipeline)
tf_dataset = tf.data.Dataset.from_generator(
    motion_dataset.gen,
    output_signature=motion_dataset.output_signature(),
)
tf_dataset_test = tf_dataset.batch(1).prefetch(tf.data.AUTOTUNE)

# Model import =========================================================================================================

tf_model = tf.keras.models.load_model(fp32_model_path, compile=False)
interpreter = tf.lite.Interpreter(model_path=str(quant_model_path))
interpreter.allocate_tensors()

# Compute metrics ======================================================================================================

tf_stats, tfl_stats = paired_evaluation_loop(tf_model, interpreter, tf_dataset_test)
tf_mpjpe_stats, tf_pmpjpe_stats, tf_mae_stats = tf_stats
tfl_mpjpe_stats, tfl_pmpjpe_stats, tfl_mae_stats = tfl_stats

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
)

write_eval_log(log_file, log)
print(f"Wrote log to {log_file}")
