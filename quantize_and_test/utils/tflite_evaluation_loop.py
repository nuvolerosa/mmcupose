"""Evaluate a TFLite model on a TF test dataset (MPJPE / PA-MPJPE / MAE)."""

from __future__ import annotations

import numpy as np
import tensorflow as tf


def _as_numpy(x) -> np.ndarray:
    if isinstance(x, np.ndarray):
        return x
    if hasattr(x, "numpy"):
        return x.numpy()
    return np.asarray(x)


def _quantize_array(x: np.ndarray, detail: dict) -> np.ndarray:
    """Cast/quantize one tensor to the interpreter input/output dtype."""
    dtype   = detail["dtype"]
    x       = np.asarray(x)

    if dtype == np.float32:
        return x.astype(np.float32)

    scale, zero_point = detail["quantization"]
    if scale == 0:
        return x.astype(dtype)

    q       = np.round(x / scale + zero_point)
    info    = np.iinfo(dtype)
    return np.clip(q, info.min, info.max).astype(dtype)


def _dequantize_array(x: np.ndarray, detail: dict) -> np.ndarray:
    """Return float32 values regardless of stored flatbuffer dtype."""
    dtype   = detail["dtype"]
    x       = np.asarray(x)

    if dtype == np.float32:
        return x.astype(np.float32)

    scale, zero_point = detail["quantization"]
    return (x.astype(np.float32) - zero_point) * scale


def run_tflite_inference(interpreter: tf.lite.Interpreter, input_array) -> np.ndarray:
    """Run one forward pass and return dequantized float32 predictions."""
    input_detail    = interpreter.get_input_details()[0]
    output_detail   = interpreter.get_output_details()[0]

    x           = _quantize_array(_as_numpy(input_array), input_detail)
    expected    = tuple(input_detail["shape"])
    if tuple(x.shape) != expected:
        raise ValueError(
            f"TFLite input shape mismatch: got {x.shape}, expected {expected}"
        )

    interpreter.set_tensor(input_detail["index"], x)
    interpreter.invoke()
    out = interpreter.get_tensor(output_detail["index"])
    return _dequantize_array(out, output_detail)


def tflite_evaluation_loop(
    interpreter: tf.lite.Interpreter,
    tf_dataset_test,
    feature_indices: tuple[int, ...] | list[int] | None = None,
):
    """Evaluate final-frame pose metrics for a TFLite interpreter.

    ``interpreter`` must already have ``allocate_tensors()`` called.
    Optional ``feature_indices`` gathers input channels (e.g. xyz-only ablations)
    so ``C`` matches the quantized model; omit it for full xyzrdi inputs.
    Returns ``(mpjpe_stats, pampjpe_stats, mae_stats)`` using
    ``quantize_and_test.utils.metrics.statistics``.
    """
    from quantize_and_test.utils.metrics import last_frame_mae, mpjpe, pampjpe, statistics

    mpjpe_vals: list[float] = []
    pmpjpe_vals: list[float] = []
    mae_vals: list[float] = []
    idxs = None if feature_indices is None else list(feature_indices)

    for batch in tf_dataset_test:
        target  = _as_numpy(batch["target"])
        x       = _as_numpy(batch["input"])
        if idxs is not None:
            x = x[..., idxs]
        pred = run_tflite_inference(interpreter, x)

        mae = last_frame_mae(pred, target)
        mpjpe_vals.append(mpjpe(pred, target))
        pmpjpe_vals.append(pampjpe(pred, target))
        mae_vals.append(mae)

    mpjpe_stats     = statistics(np.stack(mpjpe_vals))
    pmpjpe_stats    = statistics(np.stack(pmpjpe_vals))
    mae_stats       = statistics(np.stack(mae_vals))

    return mpjpe_stats, pmpjpe_stats, mae_stats
