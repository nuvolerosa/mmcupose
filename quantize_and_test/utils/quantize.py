"""Shared helpers for quantization summaries and baseline forward checks."""

from __future__ import annotations

import numpy as np
import tensorflow as tf


def quantization_sanity_check(interpreter) -> None:
    int8_tens   = 0
    int16_tens  = 0
    int32_tens  = 0
    int64_tens  = 0
    fp_tens     = 0
    other_tens  = 0
    fp_dict     = {"name": [], "dtype": []}
    for t in interpreter.get_tensor_details():
        if t["dtype"] == np.int8:
            int8_tens += 1
        elif t["dtype"] == np.int16:
            int16_tens += 1
        elif t["dtype"] == np.int32:
            int32_tens += 1
        elif t["dtype"] == np.int64:
            int64_tens += 1
        elif np.issubdtype(t["dtype"], np.floating):
            fp_tens += 1
            fp_dict["name"].append(t["name"])
            fp_dict["dtype"].append(t["dtype"])
        else:
            other_tens += 1
    print(f"\n---> {int8_tens} INT8 tensors found")
    print(f"\n---> {int16_tens} INT16 tensors found")
    print(f"\n---> {int32_tens} INT32 tensors found")
    print(f"\n---> {int64_tens} INT64 tensors found")
    print(f"\n---> {fp_tens} FP tensors found")
    print(f"\n---> {other_tens} Others tensors found")
    for name, dtype in zip(fp_dict["name"], fp_dict["dtype"]):
        print(f"{name} --> {dtype}")
    print("\n---> Input dtype:", {interpreter.get_input_details()[0]["dtype"]})
    print("---> Output dtype:", {interpreter.get_output_details()[0]["dtype"]})


# Alias used by the quantization runners.
tensor_type_list = quantization_sanity_check


def sanity_check(
    dynamic_model: tf.keras.Model,
    static_model: tf.keras.Model,
    input_shape: tuple[int, ...],
    *,
    atol: float = 1e-5,
) -> None:
    """Verify static export graph matches the trained dynamic model on a dummy input."""
    dummy           = tf.zeros((1, *input_shape), dtype=tf.float32)
    pred_dynamic    = dynamic_model(dummy, training=False)
    pred_static     = static_model(dummy, training=False)
    max_abs_diff    = float(tf.reduce_max(tf.abs(pred_dynamic - pred_static)))
    if not np.isfinite(max_abs_diff):
        raise RuntimeError("Forward verification failed: model output difference contains NaN or infinity")
    print(f"Output check: max |dynamic - static| = {max_abs_diff:.6e}")
    if max_abs_diff > atol:
        raise RuntimeError(
            "Static model output diverges from dynamic model "
            f"(max diff={max_abs_diff:.6e}, atol={atol:.6e})"
        )
