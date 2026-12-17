"""Pose accuracy, summary statistics, and model-size metrics for evaluation."""

from pathlib import Path

import numpy as np
import tensorflow as tf


def _last_frame_joints(pose: np.ndarray) -> np.ndarray:
    """Return [joints, 3] from flat coordinates or an unbatched/batch-one sequence.

    Accepted layouts: [3J], [T, 3J], [1, T, 3J], [J, 3], [T, J, 3],
    and [1, T, J, 3]. Structured joint coordinates take precedence when the
    last dimension is 3. Sequence inputs contribute only their final frame.
    """
    pose    = np.asarray(pose)
    if pose.ndim == 0 or pose.size == 0:
        raise ValueError("Pose coordinates must be a nonempty array")
    if pose.ndim == 1:
        frame   = pose
    elif pose.shape[-1] == 3:
        if pose.ndim == 2:
            frame   = pose
        elif pose.ndim == 3:
            frame   = pose[-1]
        elif pose.ndim == 4 and pose.shape[0] == 1:
            frame   = pose[0, -1]
        else:
            raise ValueError(f"Expected a pose or batch-one pose sequence, got {pose.shape}")
    elif pose.ndim == 2:
        frame   = pose[-1]
    elif pose.ndim == 3 and pose.shape[0] == 1:
        frame   = pose[0, -1]
    else:
        raise ValueError(f"Expected a pose or batch-one pose sequence, got {pose.shape}")
    if frame.size % 3:
        raise ValueError(f"Pose coordinates must contain XYZ triples, got {pose.shape}")
    return frame.reshape(-1, 3)


def _last_frame_pair(preds: np.ndarray, gts: np.ndarray):
    """Extract matching predicted and target joint arrays."""
    pred    = _last_frame_joints(preds)
    gt      = _last_frame_joints(gts)
    if pred.shape != gt.shape:
        raise ValueError(f"Predicted and target joint shapes differ: {pred.shape} vs {gt.shape}")
    return pred, gt


def last_frame_mae(preds: np.ndarray, gts: np.ndarray) -> float:
    """Return mean absolute coordinate error for the last frame, in input units."""
    pred, gt = _last_frame_pair(preds, gts)
    return float(np.mean(np.abs(pred - gt)))


def mpjpe(preds: np.ndarray, gts: np.ndarray) -> float:
    """Return mean Euclidean joint error for the last frame, in input units."""
    pred, gt    = _last_frame_pair(preds, gts)
    return float(np.linalg.norm(pred - gt, axis=1).mean())


def pampjpe(preds: np.ndarray, gts: np.ndarray) -> float:
    """Return last-frame MPJPE after scale, proper rotation, and translation alignment."""
    pred, gt    = _last_frame_pair(preds, gts)
    pred        = pred.astype(np.float64)
    gt          = gt.astype(np.float64)

    mu_pred         = pred.mean(axis=0, keepdims=True)
    mu_gt           = gt.mean(axis=0, keepdims=True)
    pred_centered   = pred - mu_pred
    gt_centered     = gt - mu_gt
    denominator     = np.sum(pred_centered ** 2)
    if denominator == 0:
        # A collapsed prediction can only be translated to the target centroid.
        aligned = np.broadcast_to(mu_gt, gt.shape)
    else:
        u, singular_values, vt  = np.linalg.svd(pred_centered.T @ gt_centered)
        signs                   = np.ones(3)
        if np.linalg.det(u @ vt) < 0:
            signs[-1]   = -1
        # Row-vector convention: aligned = scale * centered_prediction @ rotation.
        rotation    = (u * signs) @ vt
        scale       = float(np.dot(singular_values, signs) / denominator)
        aligned     = scale * (pred_centered @ rotation) + mu_gt
    return float(np.linalg.norm(aligned - gt, axis=1).mean())


def statistics(values, p0=25, p1=75):
    """Return median, lower/upper percentiles, mean, and standard deviation."""
    median  = np.median(values)
    q1      = np.percentile(values, p0)
    q3      = np.percentile(values, p1)
    mean    = np.mean(values)
    std     = np.std(values)
    return median, q1, q3, mean, std


def count_keras_parameters(model: tf.keras.Model) -> int:
    """Return the number of weight elements in a Keras model."""
    return int(sum(w.shape.num_elements() for w in model.weights))


def flatbuffer_size_bytes(tflite_path: str | Path) -> int:
    """Return on-disk size of a ``.tflite`` flatbuffer file in bytes."""
    path = Path(tflite_path)
    if not path.is_file():
        raise FileNotFoundError(f"Missing TFLite model: {path}")
    return path.stat().st_size
