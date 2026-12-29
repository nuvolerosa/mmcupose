import numpy as np
import tensorflow as tf


def tf_evaluation_loop(
    dynamic_model,
    tf_dataset_test,
    feature_indices: tuple[int, ...] | list[int] | None = None,
):
    """Evaluate final-frame pose metrics; optional ``feature_indices`` gathers input channels."""
    from quantize_and_test.utils.metrics import last_frame_mae, mpjpe, pampjpe, statistics
    from design_and_train.utils.training import select_features

    mpjpe_vals  = []
    pmpjpe_vals = []
    mae_vals    = []
    idxs        = None if feature_indices is None else tuple(feature_indices)

    for batch in tf_dataset_test:
        if idxs is not None:
            batch = select_features(batch, idxs)
        target  = batch["target"]
        pred    = dynamic_model(batch["input"], training=False)
        mae     = last_frame_mae(pred, target)
        mpjpe_vals.append(mpjpe(pred, target))
        pmpjpe_vals.append(pampjpe(pred, target))
        mae_vals.append(mae)

    mpjpe_stats     = statistics(np.stack(mpjpe_vals))
    pmpjpe_stats    = statistics(np.stack(pmpjpe_vals))
    mae_stats       = statistics(np.stack(mae_vals))

    return mpjpe_stats, pmpjpe_stats, mae_stats


def paired_evaluation_loop(
    dynamic_model,
    interpreter,
    tf_dataset_test,
    feature_indices: tuple[int, ...] | list[int] | None = None,
):
    """Evaluate both models on identical inputs, optionally selecting channels once."""
    from quantize_and_test.utils.metrics import last_frame_mae, mpjpe, pampjpe, statistics
    from quantize_and_test.utils.tflite_evaluation_loop import run_tflite_inference
    from design_and_train.utils.training import select_features

    tf_values   = [[], [], []]
    tfl_values  = [[], [], []]
    idxs        = None if feature_indices is None else tuple(feature_indices)

    for batch in tf_dataset_test:
        if idxs is not None:
            batch = select_features(batch, idxs)
        inputs      = batch["input"]
        target      = batch["target"]
        tf_pred     = dynamic_model(inputs, training=False)
        tfl_pred    = run_tflite_inference(interpreter, inputs)
        tf_mae      = last_frame_mae(tf_pred, target)
        tfl_mae     = last_frame_mae(tfl_pred, target)

        for values, pred, mae in (
            (tf_values, tf_pred, tf_mae),
            (tfl_values, tfl_pred, tfl_mae),
        ):
            values[0].append(mpjpe(pred, target))
            values[1].append(pampjpe(pred, target))
            values[2].append(mae)

    tf_stats    = tuple(statistics(np.stack(values)) for values in tf_values)
    tfl_stats   = tuple(statistics(np.stack(values)) for values in tfl_values)
    return tf_stats, tfl_stats
