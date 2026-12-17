"""Static batch-one inference graph for BGF_wa."""

import tensorflow as tf
from tensorflow.keras import Model

from models.static.model_design.blocks.submodules import BasePointNet, GlobalPointNet, SimpleKpFusionHead
from models.static.model_design.blocks.submodules import GlobalLSTMx3 as GlobalRNN


class static_model(Model):
    """Base Module + Global Module + Fusion head (with attention, lstmx3)."""

    def __init__(self, njoint: int):
        super().__init__()
        self.base_pointnet  = BasePointNet()
        self.gpointnet      = GlobalPointNet()
        self.grnn           = GlobalRNN()
        self.fusion_module  = SimpleKpFusionHead(njoint=njoint)

    def call(self, input_tensor, training=False):
        """Map a batch-one radar window to flattened joint coordinates per frame."""
        flat_input  = tf.reshape(input_tensor, [32, 64, 6])
        x           = self.base_pointnet(flat_input, training=training)  # [32, 64, 28]
        x           = self.gpointnet(x, training=training)
        x           = tf.reshape(x, [1, 32, 64])  # [1, 32, 64]
        x           = self.grnn(x, training=training)
        x           = self.fusion_module(x, training=training)
        return x
