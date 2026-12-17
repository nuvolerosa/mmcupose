import argparse
import sys
from pathlib import Path

import numpy as np
import tensorflow as tf

from design_and_train.config.resolve import load_baseline_config
from quantize_and_test.utils.quantize import sanity_check, tensor_type_list
from quantize_and_test.utils.build import fix_tflite_shapes_for_tflm

REPO_ROOT = Path(__file__).resolve().parents[2]
QUANTIZE_AND_TEST_ROOT = Path(__file__).resolve().parent.parent
DESIGN_AND_TRAIN_ROOT = REPO_ROOT / "design_and_train"
sys.path.insert(0, str(DESIGN_AND_TRAIN_ROOT))
sys.path.insert(0, str(REPO_ROOT))

from utils.training import set_global_seed, DEFAULT_SEED

# parse arguments ======================================================================================================
parser = argparse.ArgumentParser()
parser.add_argument("--baseline", choices=["large_baseline", "tiny_baseline"], default="tiny_baseline")
parser.add_argument("--dataset", type=str)
parser.add_argument("--data_spec", type=str)
parser.add_argument("--hpid", type=str)
parser.add_argument("--quantization", choices=["int8", "int8xint16", "dynamic"], default="int8")
parser.add_argument("--channels", default="xyzrdi")
parser.add_argument("--seed", type=int, default=DEFAULT_SEED)
args = parser.parse_args()

baseline        = args.baseline
dataset         = args.dataset
data_spec       = args.data_spec
hpid            = args.hpid
quantization    = args.quantization
channels        = args.channels
set_global_seed(int(args.seed))
print(f"*** seed={args.seed} ***")

# load training configuration ==========================================================================================
cfg         = load_baseline_config(baseline, dataset, hpid, split="train", data_spec=data_spec)
train_cfg   = cfg.train_cfg
hpid        = cfg.hpid

# model config
input_shape = (cfg.num_frames, cfg.point_cloud_size, 6)
num_joints = len(cfg.keypoints_involved)
num_outputs = num_joints * 3

# define paths =========================================================================================================
train_root = REPO_ROOT / cfg.train_root.strip("/")

rep_data_path = QUANTIZE_AND_TEST_ROOT / "rep_datasets" / f"{dataset}_{data_spec}_{channels}.npy"

fp32_model_path = (train_root / dataset / hpid / "saved_model")
checkpoint_path = (train_root / dataset / hpid / "checkpoint")

model_stem          = train_cfg['train_id']+baseline+hpid
quant_model_path    = (QUANTIZE_AND_TEST_ROOT / "quant_models" / "baselines" / baseline / quantization / f'{model_stem}.tflite')

# Import static model ==================================================================================================
if baseline == "large_baseline":
    raise ValueError(
    "large_baseline quantization is not supported"
    "(use tiny_baseline for INT8 PTQ).")

elif baseline == "tiny_baseline":

    dummy = tf.zeros((1, *input_shape), dtype=tf.float32)
    # SavedModel Lambdas reference keras.backend as `K`; import the training
    # module first, then rebuild from weights into the static TFLM graph.
    import keras.backend as K  # noqa: F401
    import models.tiny_baseline.tinyssimo  # noqa: F401 — registers Lambda globals
    from models.tiny_baseline.tinyssimo import get_tinyssimonn as get_tinyssimonn_train
    from models.static.tiny_baseline.tinyssimo import get_tinyssimonn as get_tinyssimonn_static
    from models.static.tiny_baseline.weights import copy_weights_from_tiny_baseline

    try:
        dynamic_model = tf.keras.models.load_model(
            fp32_model_path,
            compile=False,
            custom_objects={"K": K},
        )
    except Exception as exc:
        print(f"SavedModel load failed ({exc}); rebuilding architecture + load_weights")
        dynamic_model = get_tinyssimonn_train(
            input_shape,
            cnn_cfg=cfg.model_config["cnn_cfg"],
            tcn_cfg=cfg.model_config["tcn_cfg"],
            reg_cfg=cfg.model_config["reg_cfg"],
            num_outputs=num_outputs,
        )
        _ = dynamic_model(dummy, training=False)
        dynamic_model.load_weights(str(fp32_model_path))

    dynamic_model.summary()
    _ = dynamic_model(dummy, training=False)

    static_model = get_tinyssimonn_static(input_shape, num_outputs)
    _ = static_model(dummy, training=False)

    copied, skipped = copy_weights_from_tiny_baseline(dynamic_model, static_model)
    print(f"\nWeight transfer: copied={copied}, skipped={skipped}\n")
    static_model.summary()
    sanity_check(dynamic_model, static_model, input_shape, atol=1e-5)

# Quantize model and convert it to TFLM ================================================================================
rep_data_inputs = np.load(rep_data_path, allow_pickle=True)
def representative_data_gen():
    for input_tensor in rep_data_inputs:
        yield [input_tensor]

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
tflite_model = converter.convert()

tflite_model, n_shape_fixes = fix_tflite_shapes_for_tflm(tflite_model)

# Save model ===========================================================================================================
quant_model_path.parent.mkdir(parents=True, exist_ok=True)
quant_model_path.write_bytes(tflite_model)

interpreter = tf.lite.Interpreter(model_content=tflite_model)
interpreter.allocate_tensors()
tensor_type_list(interpreter)
