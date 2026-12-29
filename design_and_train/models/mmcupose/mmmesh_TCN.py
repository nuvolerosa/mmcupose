"""GF_woa_1tb predictor using the input study's two-layer causal TCN."""

import tensorflow as tf
from tensorflow.keras import Model

from design_and_train.models.model_design.blocks.submodules import (
    GlobalPointNet, GlobalTCN, FusionHead,
)


class MmMeshPredictorTF(Model):
    """Global Module + Fusion head (without attention, tcnx2)."""

    def __init__(self, _njoint=19, _loss="mae"):
        super().__init__()
        if _loss not in ("mae", "mse"):
            raise ValueError(f"Unsupported loss: {_loss!r}")
        self._loss              = _loss
        self.global_pointnet    = GlobalPointNet(_att=False)
        self.global_rnn         = GlobalTCN(_anchor=False)
        self.fusion_module      = FusionHead(njoint=_njoint)

    def call(self, input_tensor, training=False):
        """Map selected input features to per-frame joint coordinates."""
        _, frames, points, channels = input_tensor.shape
        batch_size                  = tf.shape(input_tensor)[0]
        x                           = tf.reshape(input_tensor, [batch_size * frames, points, channels])
        x                           = self.global_pointnet(x, training=training)
        x                           = tf.reshape(x, [batch_size, frames, x.shape[-1]])
        x                           = self.global_rnn(x)
        return self.fusion_module(x)

    def compute_loss(self, batch_inputs):
        """Compute the configured loss with BatchNorm in training mode."""
        pred    = self(batch_inputs["input"], training=True)
        target  = batch_inputs["target"]
        if self._loss == "mae":
            return tf.reduce_mean(tf.keras.losses.mae(target, pred))
        return tf.reduce_mean(tf.keras.losses.mse(target, pred))
