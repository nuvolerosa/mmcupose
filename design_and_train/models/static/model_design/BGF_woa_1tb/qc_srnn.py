"""Static single-layer SRNN with base PointNet and no attention."""

import tensorflow as tf
from tensorflow.keras import Model
from models.static.model_design.blocks.submodules import (
    BasePointNet,
    GlobalPointNetWOAtt,
    GlobalSimpleRNN,
    SimpleKpFusionHead,
)


class static_model(Model):
    """Base Module + Global Module + Fusion head (without attention, srnnx1)."""

    def __init__(self, njoint: int):
        """Build the static BGF_woa_1tb graph for the requested joint count."""
        super().__init__()
        self.base_pointnet  = BasePointNet()
        self.gpointnet      = GlobalPointNetWOAtt()
        self.grnn           = GlobalSimpleRNN()
        self.fusion_module  = SimpleKpFusionHead(njoint=njoint)

    def call(self, input_tensor, training=False):
        """Predict every frame from one 32-frame, 64-point radar window."""
        x   = tf.reshape(input_tensor, [32, 64, 6])
        x   = self.base_pointnet(x, training=training)
        x   = self.gpointnet(x, training=training)
        x   = tf.reshape(x, [1, 32, 64])
        x   = self.grnn(x, training=training)
        return self.fusion_module(x, training=training)
