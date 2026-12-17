import os
import random

import numpy as np
import tensorflow as tf

TRAINING_LOG_HEADER = (
    "Training Logs\n"
    "====================================\n"
)

DEFAULT_SEED    = 42

def set_global_seed(seed: int = DEFAULT_SEED) -> None:
    """Seed Python, NumPy, and TensorFlow RNGs for reproducible training."""
    os.environ["PYTHONHASHSEED"]    = str(seed)
    random.seed(seed)
    np.random.seed(seed)
    tf.random.set_seed(seed)


def init_training_log(log_path: str) -> None:
    """Initiate a file to store training history"""
    if not os.path.exists(log_path):
        with open(log_path, "a") as f:
            f.write(TRAINING_LOG_HEADER)

def make_train_step():
    """Execute a training step"""
    @tf.function
    def train_step(batch, model, optimizer):
        with tf.GradientTape() as tape:
            loss    = model.compute_loss(batch)
        gradients   = tape.gradient(loss, model.trainable_variables)
        optimizer.apply_gradients(zip(gradients, model.trainable_variables))
        return loss
    return train_step


def select_features(batch, feature_indices: tuple[int, ...]):
    """Gather input channels (e.g. xyz-only) from a full xyzrdi batch dict."""
    idxs    = tf.constant(feature_indices, dtype=tf.int32)
    return {
        "input": tf.gather(batch["input"], idxs, axis=-1),
        "target": batch["target"],
    }
