"""Static BGF_woa_1tb/SRNN graph for batch-one TFLite conversion."""

import tensorflow as tf
from tensorflow.keras import Model

from design_and_train.models.mmcupose.blocks.submodules import (
    BasePointNet,
    GlobalPointNet,
    GlobalSimpleRNN,
    FusionHead,
)


class static_model(Model):
    """Use the training blocks with a fixed batch of one and static input layout."""

    def __init__(self, njoint: int):
        super().__init__()
        self.base_pointnet  = BasePointNet()
        self.gpointnet      = GlobalPointNet()
        self.grnn           = GlobalSimpleRNN()
        self.fusion_module  = FusionHead(njoint=njoint)

    def call(self, input_tensor, training=False):
        """Predict every frame for the supplied fixed frames/points dimensions."""
        _, frames, points, channels = input_tensor.shape
        x                           = tf.reshape(input_tensor, [frames, points, channels])
        x                           = self.base_pointnet(x, training=training)
        x                           = self.gpointnet(x, training=training)
        x                           = tf.reshape(x, [1, frames, x.shape[-1]])
        x                           = self.grnn(x, training=training)
        return self.fusion_module(x, training=training)
