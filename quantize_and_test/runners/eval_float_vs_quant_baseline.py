import argparse
import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[2]
QUANTIZE_AND_TEST_ROOT = Path(__file__).resolve().parent.parent
DESIGN_AND_TRAIN_ROOT = REPO_ROOT / "design_and_train"
sys.path.insert(0, str(DESIGN_AND_TRAIN_ROOT))
sys.path.insert(0, str(REPO_ROOT))

import tensorflow as tf

from config.resolve import (
    BASELINE_MODULES, HYPERP_ATTR, INFO_ATTR, KNOWN_DATASETS, load_baseline_config,
)
from dataset.dataset_generator import TfDatasetGenerator
from quantize_and_test.utils.tf_evaluation_loop import tf_evaluation_loop, paired_evaluation_loop
from quantize_and_test.utils.metrics import count_keras_parameters, flatbuffer_size_bytes
from quantize_and_test.utils.eval_log import (
    build_eval_log, build_keras_eval_log, write_eval_log,
)
from utils.training import set_global_seed, DEFAULT_SEED

# Parse arguments ======================================================================================================
parser = argparse.ArgumentParser()
parser.add_argument("--baseline", choices=tuple(BASELINE_MODULES), required=True)
parser.add_argument("--dataset", choices=KNOWN_DATASETS, required=True)
parser.add_argument("--hpid", choices=tuple(HYPERP_ATTR), required=True)
parser.add_argument("--split", choices=tuple(INFO_ATTR), required=True)
parser.add_argument(
    "--quantization", choices=["no_quant", "int8", "int8xint16", "dynamic"], required=True,
    help="large_baseline: no_quant; tiny_baseline: int8, int8xint16, or dynamic",
)
parser.add_argument("--seed", type=int, default=DEFAULT_SEED)
args = parser.parse_args()

if args.baseline == "large_baseline" and args.quantization != "no_quant":
    parser.error("large_baseline supports float evaluation only; use --quantization no_quant")
if args.baseline == "tiny_baseline" and args.quantization == "no_quant":
    parser.error("tiny_baseline requires --quantization int8, int8xint16, or dynamic")

baseline        = args.baseline
dataset         = args.dataset
hpid            = args.hpid
split           = args.split
quantization    = args.quantization
set_global_seed(int(args.seed))

# Load training configuration ==========================================================================================
cfg         = load_baseline_config(baseline, dataset, hpid, split=split)
train_cfg   = cfg.train_cfg

# Build paths ==========================================================================================================
data_root   = (REPO_ROOT / cfg.data_root.lstrip("/"))
train_root  = (REPO_ROOT / cfg.train_root.strip("/"))

fp32_model_path     = (train_root / dataset / hpid / "saved_model")

model_stem          = train_cfg['train_id']+baseline+hpid
model_id            = baseline  # log field (e.g. large_baseline); model_stem is for paths only
quant_model_path    = (QUANTIZE_AND_TEST_ROOT / "quant_models" / "baselines" / baseline / quantization / f'{model_stem}.tflite')
log_file            = (QUANTIZE_AND_TEST_ROOT / 'logs_int' / 'baselines' / baseline / quantization / f"{model_stem}_{split}.txt")

# Build dataset ========================================================================================================
motion_dataset  = TfDatasetGenerator(cfg.data_info, data_root, cfg.data_prefix, cfg.pipeline)
tf_dataset      = tf.data.Dataset.from_generator(   motion_dataset.gen,
                                                    output_signature = motion_dataset.output_signature()
                                                )
tf_dataset_test = (tf_dataset.batch(1).prefetch(tf.data.AUTOTUNE))

# Load models ==========================================================================================================

if baseline == "tiny_baseline":
    # SavedModel Lambdas capture keras.backend as `K`.
    import keras.backend as K  # noqa: F401
    import models.tiny_baseline.tinyssimo  # noqa: F401
    from models.tiny_baseline.tinyssimo import get_tinyssimonn

    try:
        tf_model = tf.keras.models.load_model(
            fp32_model_path,
            compile=False,
            custom_objects={"K": K},
        )
    except Exception as exc:
        print(f"SavedModel load failed ({exc}); rebuilding + load_weights")
        input_shape = (cfg.num_frames, cfg.point_cloud_size, 6)
        num_outputs = len(cfg.keypoints_involved) * 3
        tf_model = get_tinyssimonn(
            input_shape,
            cnn_cfg=cfg.model_config["cnn_cfg"],
            tcn_cfg=cfg.model_config["tcn_cfg"],
            reg_cfg=cfg.model_config["reg_cfg"],
            num_outputs=num_outputs,
        )
        _ = tf_model(tf.zeros((1, *input_shape), dtype=tf.float32), training=False)
        tf_model.load_weights(str(fp32_model_path))
if baseline == "large_baseline":
    tf_model = tf.keras.models.load_model(fp32_model_path, compile=False)

# Run Keras evaluation =================================================================================================
if baseline == "large_baseline":
    tf_mpjpe_stats, tf_pmpjpe_stats, tf_mae_stats = tf_evaluation_loop(tf_model, tf_dataset_test)

# Count total model parameters
n_params            = count_keras_parameters(tf_model)

# Run paired Keras and TFLite evaluation ===============================================================================
if baseline == "tiny_baseline":
    interpreter         = tf.lite.Interpreter(model_path=str(quant_model_path))
    interpreter.allocate_tensors()
    tf_stats, tfl_stats = paired_evaluation_loop(tf_model, interpreter, tf_dataset_test)
    tf_mpjpe_stats, tf_pmpjpe_stats, tf_mae_stats = tf_stats
    tfl_mpjpe_stats, tfl_pmpjpe_stats, tfl_mae_stats = tfl_stats
    flatbuffer_bytes = flatbuffer_size_bytes(quant_model_path)

# Produce evaluation logs ==============================================================================================
if baseline == "large_baseline":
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
if baseline == "tiny_baseline":
    log = build_eval_log(
        baseline=baseline,
        dataset=f"{dataset}_{split}",
        hyperp_train_id=hpid,
        train_id=train_cfg["train_id"],
        model_id=model_id,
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