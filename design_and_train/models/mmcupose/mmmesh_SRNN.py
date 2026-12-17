"""The mmcupose predictor: BGF_woa_1tb with a single SimpleRNN layer."""

import tensorflow as tf
from tensorflow.keras import Model

from design_and_train.models.mmcupose.blocks.submodules import (
    BasePointNet, GlobalPointNet, GlobalSimpleRNN, FusionHead,
)

class MmMeshPredictorTF(Model):
    """Predict every frame using base/global PointNets, one SRNN, and fusion."""

    def __init__(self, _njoint=19, _loss="mae"):
        super().__init__()
        if _loss not in ("mae", "mse"):
            raise ValueError(f"Unsupported loss: {_loss!r}")
        self._loss              = _loss
        self.base_pointnet      = BasePointNet()
        self.global_pointnet    = GlobalPointNet()
        self.global_rnn         = GlobalSimpleRNN()
        self.fusion_module      = FusionHead(njoint=_njoint)

    def call(self, input_tensor, training=False):
        """Map [batch, frames, points, channels] to [batch, frames, joints * 3]."""
        _, frames, points, channels = input_tensor.shape
        batch_size                  = tf.shape(input_tensor)[0]
        x                           = tf.reshape(input_tensor, [batch_size * frames, points, channels])
        x                           = self.base_pointnet(x, training=training)
        x                           = self.global_pointnet(x, training=training)
        x                           = tf.reshape(x, [batch_size, frames, x.shape[-1]])
        x                           = self.global_rnn(x, training=training)
        return self.fusion_module(x)

    def compute_loss(self, batch_inputs):
        """Compute the configured loss with BatchNorm in training mode."""
        pred    = self(batch_inputs["input"], training=True)
        target  = batch_inputs["target"]
        if self._loss == "mae":
            return tf.reduce_mean(tf.keras.losses.mae(target, pred))
        return tf.reduce_mean(tf.keras.losses.mse(target, pred))
