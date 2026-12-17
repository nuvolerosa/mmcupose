"""Format float-vs-quantized evaluation reports."""

from __future__ import annotations

from pathlib import Path

import tensorflow as tf


def _stats_tuple(stats):
    if isinstance(stats, dict):
        return (
            stats["median"],
            stats["q1"],
            stats["q3"],
            stats["mean"],
            stats["std"],
        )
    if len(stats) == 5:
        return stats
    median, q1, q3, mean = stats
    return median, q1, q3, mean, None


def _format_metric_line(name: str, stats, *, scale: float = 100.0) -> str:
    """Format one metric row: median (IQR) and mean ± std in cm."""
    median, q1, q3, mean, std   = _stats_tuple(stats)
    mean_str                    = f"{mean * scale:.4f} cm"
    if std is not None:
        mean_str = f"{mean * scale:.4f} ± {std * scale:.4f} cm"
    return (
        f"||{name}: {median * scale:.4f} ({-(median - q1) * scale:.4f}, "
        f"+{(q3 - median) * scale:.4f}) cm || "
        f"{name} (mean ± std): {mean_str} ||"
    )


def _build_header(
    *,
    title: str,
    baseline: str,
    dataset: str,
    hyperp_train_id: str,
    train_id: str,
    model_id: str,
    n_keypoints: int,
) -> list[str]:
    return [
        title,
        f"Baseline: {baseline}",
        f"Dataset: {dataset}",
        f"Hyperparameter set: {hyperp_train_id}",
        f"Train id: {train_id}",
        f"Model id: {model_id}",
        f"Keypoints: {n_keypoints}",
        "Metric scope: final frame",
        "",
    ]


def _format_metrics_section(
    heading: str,
    mae_stats,
    mpjpe_stats,
    pmpjpe_stats,
) -> list[str]:
    return [
        heading,
        f"MEDIAN --> {_format_metric_line('MAE', mae_stats)}",
        f"          {_format_metric_line('MPJPE', mpjpe_stats)}",
        f"          {_format_metric_line('P-MPJPE', pmpjpe_stats)}",
        "",
    ]


def build_keras_eval_log(
    *,
    baseline: str,
    dataset: str,
    hyperp_train_id: str,
    train_id: str,
    model_id: str,
    fp32_model_path: Path,
    n_keypoints: int,
    n_params: int,
    tf_mpjpe_stats,
    tf_pmpjpe_stats,
    tf_mae_stats,
) -> str:
    """Build an evaluation log for the float Keras SavedModel only."""
    float32_weight_bytes    = n_params * 4
    lines                   = _build_header(
        title="Keras float evaluation",
        baseline=baseline,
        dataset=dataset,
        hyperp_train_id=hyperp_train_id,
        train_id=train_id,
        model_id=model_id,
        n_keypoints=n_keypoints,
    )
    lines.extend(
        [
            "Paths",
            f"  Keras SavedModel: {fp32_model_path.resolve()}",
            "",
            "Model size",
            f"  Keras parameters (total): {n_params:,}",
            f"  Float32 weight bytes (params x 4): {float32_weight_bytes:,} ({float32_weight_bytes / 1024:.2f} KB)",
            "",
        ]
    )
    lines.extend(
        _format_metrics_section(
            "=== TensorFlow Keras (float SavedModel) ===",
            tf_mae_stats,
            tf_mpjpe_stats,
            tf_pmpjpe_stats,
        )
    )
    return "\n".join(lines)


def build_eval_log(
    *,
    baseline: str,
    dataset: str,
    hyperp_train_id: str,
    train_id: str,
    model_id: str,
    fp32_model_path: Path,
    quant_model_path: Path,
    n_keypoints: int,
    n_params: int,
    flatbuffer_bytes: int,
    tf_mpjpe_stats,
    tf_pmpjpe_stats,
    tf_mae_stats,
    tfl_mpjpe_stats,
    tfl_pmpjpe_stats,
    tfl_mae_stats,
    interpreter: tf.lite.Interpreter,
    data_spec: str | None = None,
    feature: str | None = None,
) -> str:
    float32_weight_bytes    = n_params * 4
    compression_pct         = (1.0 - flatbuffer_bytes / float32_weight_bytes) * 100.0

    lines = [
        "Float vs quantized evaluation",
        f"Baseline: {baseline}",
        f"Dataset: {dataset}",
        f"Hyperparameter set: {hyperp_train_id}",
        f"Train id: {train_id}",
        f"Model id: {model_id}",
    ]
    if data_spec is not None:
        lines.append(f"Data spec: {data_spec}")
    if feature is not None:
        lines.append(f"Feature: {feature}")
    lines.extend(
        [
            f"Keypoints: {n_keypoints}",
        "Metric scope: final frame",
            "",
            "Paths",
            f"  Keras SavedModel: {Path(fp32_model_path).resolve()}",
            f"  TFLite flatbuffer: {Path(quant_model_path).resolve()}",
            "",
            "Model size",
            f"  Keras parameters (total): {n_params:,}",
            f"  Float32 weight bytes (params x 4): {float32_weight_bytes:,} ({float32_weight_bytes / 1024:.2f} KB)",
            f"  TFLite flatbuffer bytes: {flatbuffer_bytes:,} ({flatbuffer_bytes / 1024:.2f} KB)",
            f"  Flatbuffer vs float32 weights: {compression_pct:.1f}% smaller",
            "",
            "TFLite I/O",
            f"  Input dtype: {interpreter.get_input_details()[0]['dtype']}, "
            f"shape: {tuple(interpreter.get_input_details()[0]['shape'])}",
            f"  Output dtype: {interpreter.get_output_details()[0]['dtype']}, "
            f"shape: {tuple(interpreter.get_output_details()[0]['shape'])}",
            "",
            "=== 1) TensorFlow Keras (float SavedModel) ===",
            f"MEDIAN --> {_format_metric_line('MAE', tf_mae_stats)}",
            f"          {_format_metric_line('MPJPE', tf_mpjpe_stats)}",
            f"          {_format_metric_line('P-MPJPE', tf_pmpjpe_stats)}",
            "",
            "=== 2) Quantized TFLite ===",
            f"MEDIAN --> {_format_metric_line('MAE', tfl_mae_stats)}",
            f"          {_format_metric_line('MPJPE', tfl_mpjpe_stats)}",
            f"          {_format_metric_line('P-MPJPE', tfl_pmpjpe_stats)}",
            "",
            "=== Delta (TFLite - Keras), median ===",
        ]
    )

    tf_mpjpe_m      = _stats_tuple(tf_mpjpe_stats)[0]
    tfl_mpjpe_m     = _stats_tuple(tfl_mpjpe_stats)[0]
    tf_pmpjpe_m     = _stats_tuple(tf_pmpjpe_stats)[0]
    tfl_pmpjpe_m    = _stats_tuple(tfl_pmpjpe_stats)[0]
    tf_mae_m        = _stats_tuple(tf_mae_stats)[0]
    tfl_mae_m       = _stats_tuple(tfl_mae_stats)[0]

    lines.extend(
        [
            f"  MAE:     {(tfl_mae_m - tf_mae_m) * 100:+.4f} cm",
            f"  MPJPE:   {(tfl_mpjpe_m - tf_mpjpe_m) * 100:+.4f} cm",
            f"  P-MPJPE: {(tfl_pmpjpe_m - tf_pmpjpe_m) * 100:+.4f} cm",
        ]
    )
    return "\n".join(lines) + "\n"


def write_eval_log(log_path: Path, log: str) -> None:
    log_path = Path(log_path)
    log_path.parent.mkdir(parents=True, exist_ok=True)
    log_path.write_text(log, encoding="utf-8")
