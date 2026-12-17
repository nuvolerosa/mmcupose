"""Static batch-one inference graph for BGAF_wa."""

import tensorflow as tf
from tensorflow.keras import Model

from design_and_train.models.model_design.blocks.submodules import (
    BasePointNet,
    FusionHead,
    GlobalLSTMx3,
    GlobalPointNet,
)
from design_and_train.models.static.model_design.BGAF_wa.anchor_static import AnchorModuleStatic


class static_model(Model):
    """Static B=1, T=32 class for BGAF_wa (base+global+anchor+fusion+att), LSTM."""

    def __init__(self, njoint: int):
        super().__init__()
        self.base_pointnet      = BasePointNet()
        self.global_pointnet    = GlobalPointNet(_att=True)
        self.global_rnn         = GlobalLSTMx3(_anchor=True)
        self.anchor_module      = AnchorModuleStatic(rnn="lstm")
        self.fusion_module      = FusionHead(njoint=njoint)

    def call(self, input_tensor, training=False):
        """Map a batch-one radar window to flattened joint coordinates per frame."""
        flat_input      = tf.reshape(input_tensor, [32, 64, 6])
        basep_o         = self.base_pointnet(flat_input, training=training)
        globalp_o       = self.global_pointnet(basep_o, training=training)
        globalp_o       = tf.reshape(globalp_o, [1, 32, 64])
        g_vec, g_loc    = self.global_rnn(globalp_o, training=training)
        a_vec           = self.anchor_module(basep_o, g_loc, training=training)
        fusion_i        = tf.concat([g_vec, a_vec], axis=-1)
        return self.fusion_module(fusion_i, training=training)
