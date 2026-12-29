"""Batch-one GF/TCN inference graph with configurable input dimensions."""

import tensorflow as tf
from tensorflow.keras import Model

from design_and_train.models.static.model_design.blocks.submodules import (
    GlobalPointNetWOAtt,
    GlobalTCN as GlobalRNN,
    SimpleKpFusionHead,
)

_GLOBAL_FEAT_DIM = 64


class static_model(Model):
    """Combine frame encoding, temporal features, and per-frame joint regression."""

    def __init__(self, njoint: int, num_frames: int, point_cloud_size: int,
                 in_channels: int = 6):
        super().__init__()
        self.num_frames         = int(num_frames)
        self.point_cloud_size   = int(point_cloud_size)
        self.in_channels        = int(in_channels)

        self.gpointnet          = GlobalPointNetWOAtt()
        self.grnn               = GlobalRNN()
        self.fusion_module      = SimpleKpFusionHead(njoint=njoint)

    def call(self, input_tensor, training=False):
        """Map [1, frames, points, channels] to [1, frames, joints × 3]."""
        flat_input = tf.reshape(
            input_tensor,
            [self.num_frames, self.point_cloud_size, self.in_channels],
        )
        x = self.gpointnet(flat_input, training=training)
        x = tf.reshape(x, [1, self.num_frames, _GLOBAL_FEAT_DIM])
        x = self.grnn(x, training=training)
        return self.fusion_module(x, training=training)
