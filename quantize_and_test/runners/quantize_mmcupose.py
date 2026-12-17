# Repo root → ``design_and_train.*``; package root → ``config.*`` / ``utils.*``
import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[2]
DESIGN_AND_TRAIN_ROOT = REPO_ROOT / "design_and_train"
QUANTIZE_AND_TEST_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(DESIGN_AND_TRAIN_ROOT))
sys.path.insert(0, str(REPO_ROOT))

import argparse
import numpy as np
import tensorflow as tf

from design_and_train.config.resolve import load_mmcupose_config
from quantize_and_test.utils.quantize import tensor_type_list
from quantize_and_test.utils.build import build_model, fix_tflite_shapes_for_tflm
from design_and_train.utils.training import set_global_seed, DEFAULT_SEED

# Parse argument =======================================================================================================
parser = argparse.ArgumentParser()
parser.add_argument("--tb", type=str, required=True, choices=["srnn"])
parser.add_argument("--case", type=str, required=True, choices=["BGF_woa_1tb"])
parser.add_argument("--dataset", type=str, required=True)
parser.add_argument("--data_spec", type=str)
parser.add_argument("--hpid", type=str)
parser.add_argument("--quantization", choices=["int8", "int8xint16", "dynamic"], required=True)
parser.add_argument("--channels", type=str, default="xyzrdi")
parser.add_argument("--seed", type=int, default=DEFAULT_SEED)


args            = parser.parse_args()
tb              = args.tb
case            = args.case
dataset         = args.dataset
data_spec       = args.data_spec
hpid            = args.hpid
quantization    = args.quantization
channels        = args.channels
set_global_seed(int(args.seed))

# Configs ==============================================================================================================
cfg         = load_mmcupose_config(dataset, hpid, split="train", data_spec=data_spec)
train_cfg   = cfg.train_cfg

# Path / file names ====================================================================================================
rep_data_path   = (QUANTIZE_AND_TEST_ROOT / "rep_datasets" / f"{dataset}_{data_spec}_{channels}.npy")
fp32_model_path = (REPO_ROOT / cfg.train_root.strip("/") / case / dataset / hpid / tb / "saved_model")

# e.g. mmcupose_e300_f16p64_int8_BGF_woa_1tb_srnn_set_B
model_stem          = (
    f"{train_cfg['train_id'].rstrip('_')}_{data_spec}_{quantization}_{case}_{tb}{hpid}"
)
quant_model_path    = ( QUANTIZE_AND_TEST_ROOT / "quant_models" / "mmcupose" / quantization / case / f"{model_stem}.tflite")

# Build the model ======================================================================================================
njoint          = len(cfg.keypoints_involved)
input_size      = (1, cfg.num_frames, cfg.point_cloud_size, 6)
static_model    = build_model(case, tb, fp32_model_path, "mmcupose", njoint=njoint, input_size=input_size, forward_seed=args.seed)

if quantization in ("int8", "int8xint16"):
    rep_data_inputs = np.load(rep_data_path, allow_pickle=True)

    def representative_data_gen():
        for input_tensor in rep_data_inputs:
            yield [input_tensor]

# Quantize =============================================================================================================
converter = tf.lite.TFLiteConverter.from_keras_model(static_model)
converter.experimental_new_converter = True
converter._experimental_lower_tensor_list_ops = False
converter.optimizations = [tf.lite.Optimize.DEFAULT]
if quantization == "int8":
    converter.target_spec.supported_ops = [tf.lite.OpsSet.TFLITE_BUILTINS_INT8]
    converter.inference_input_type = tf.int8
    converter.inference_output_type = tf.int8
    converter.representative_dataset = representative_data_gen
elif quantization == "int8xint16":
    converter.target_spec.supported_ops = [
        tf.lite.OpsSet.EXPERIMENTAL_TFLITE_BUILTINS_ACTIVATIONS_INT16_WEIGHTS_INT8,
        tf.lite.OpsSet.TFLITE_BUILTINS,
    ]
    converter.inference_input_type = tf.int16
    converter.inference_output_type = tf.int16
    converter.representative_dataset = representative_data_gen
elif quantization == "dynamic":
    converter.optimizations = [tf.lite.Optimize.DEFAULT]

converter.allow_custom_ops = True
converter.experimental_enable_resource_variables = True

tflite_quant_model = converter.convert()
tflite_quant_model, n_shape_fixes = fix_tflite_shapes_for_tflm(tflite_quant_model)
print(f"TFLM shape fix: updated {n_shape_fixes} tensor shape(s) in flatbuffer")

# Save model ===========================================================================================================
quant_model_path.parent.mkdir(parents=True, exist_ok=True)
quant_model_path.write_bytes(tflite_quant_model)
print(f"Saved TFLite model to {quant_model_path}")

# Quantization summary =================================================================================================
interpreter = tf.lite.Interpreter(model_content=tflite_quant_model)
interpreter.allocate_tensors()
tensor_type_list(interpreter)
