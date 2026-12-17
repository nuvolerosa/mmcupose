"""TCN counterpart of the LSTM/SRNN seven-case model-design predictors.

All cases use the two-block GlobalTCN (kernels 4, 8; dilations 1, 4).
The legacy _rnn flag selects the case; it does not change TCN depth.
"""

import tensorflow as tf
from tensorflow.keras import layers, Model

# Import submodule classes
from models.model_design.blocks.submodules import BasePointNet, GlobalPointNet, GlobalTCN, FusionHead
from models.model_design.blocks.anchor_module import AnchorModule

class MmMeshPredictorTF(Model):
    def __init__(
        self,
        _base=True,
        _global=True,
        _anchor=True,
        _fusion=True,
        _att=True,
        _rnn=True,
        _njoint=19,
        _loss="mae",
    ):
        super().__init__()

        self._base      = _base
        self._global    = _global
        self._anchor    = _anchor
        self._fusion    = _fusion
        self._att       = _att
        self._rnn       = _rnn
        self._loss      = _loss
        if _loss not in ("mae", "mse"):
            raise ValueError(f"Unsupported loss: {_loss!r}")

        if self._base and self._global and self._anchor and self._fusion and self._att and self._rnn:
            # Base Module + Global Module + Anchor Module + Fusion head (with attention, tcnx2)
            self.base_pointnet      = BasePointNet()
            self.global_pointnet    = GlobalPointNet()
            self.global_rnn         = GlobalTCN(_anchor=True)
            self.anchor_module      = AnchorModule(rnn='tcn')
            self.fusion_module      = FusionHead(njoint=_njoint)
        if self._base and self._global and not self._anchor and self._fusion and _att and self._rnn:
            # Base Module + Global Module + Fusion head (with attention, tcnx2)
            self.base_pointnet      = BasePointNet()
            self.global_pointnet    = GlobalPointNet()
            self.global_rnn         = GlobalTCN(_anchor=False)
            self.fusion_module      = FusionHead(njoint=_njoint)
        if not self._base and self._global and not self._anchor and self._fusion and self._att and self._rnn:
            # Global Module + Fusion head (with attention, tcnx2)
            self.global_pointnet    = GlobalPointNet()
            self.global_rnn         = GlobalTCN(_anchor=False)
            self.fusion_module      = FusionHead(njoint=_njoint)
        if not self._base and self._global and not self._anchor and self._fusion and not self._att and self._rnn:
            # Global Module + Fusion head (without attention, tcnx2)
            self.global_pointnet    = GlobalPointNet(_att=False)
            self.global_rnn         = GlobalTCN(_anchor=False)
            self.fusion_module      = FusionHead(njoint=_njoint)
        if self._base and self._global and not self._anchor and self._fusion and not self._att and self._rnn:
            # Base Module + Global Module + Fusion head (without attention, tcnx2)
            self.base_pointnet      = BasePointNet()
            self.global_pointnet    = GlobalPointNet(_att=False)
            self.global_rnn         = GlobalTCN(_anchor=False)
            self.fusion_module      = FusionHead(njoint=_njoint)
        if self._base and self._global and not self._anchor and self._fusion and not self._att and not self._rnn:
            # Base Module + Global Module + Fusion head (without attention, tcnx2)
            self.base_pointnet      = BasePointNet()
            self.global_pointnet    = GlobalPointNet(_att=False)
            self.global_rnn         = GlobalTCN(_anchor=False)
            self.fusion_module      = FusionHead(njoint=_njoint)
        if not self._base and self._global and not self._anchor and self._fusion and not self._att and not self._rnn:
            # Global Module + Fusion head (without attention, tcnx2)
            self.global_pointnet    = GlobalPointNet(_att=False)
            self.global_rnn         = GlobalTCN(_anchor=False)
            self.fusion_module      = FusionHead(njoint=_njoint)

        if not hasattr(self, 'global_rnn'):
            raise ValueError("Unsupported model-design TCN configuration")

    def call(self, input_tensor, training = False):
        
        _, timefeatNum, pointNum, inputFeat = input_tensor.shape
        batchSize                           = tf.shape(input_tensor)[0] 
        
        flat    = tf.reshape(input_tensor, tf.concat([[batchSize * timefeatNum], [pointNum, inputFeat]], axis=0))  
        if self._base and self._global and self._anchor and self._fusion and self._att:
            basep_o         = self.base_pointnet(flat, training = training)
            globalp_o       = self.global_pointnet(basep_o, training = training) 
            globalp_o       = tf.reshape(globalp_o, [batchSize, timefeatNum, globalp_o.shape[-1]]) 
            g_vec, g_loc    = self.global_rnn(globalp_o, training = training)
            a_vec           = self.anchor_module(basep_o, g_loc, batch_size = batchSize, training = training)
            fusion_i        = tf.concat([g_vec, a_vec], axis = -1)
            fusion_o        = self.fusion_module(fusion_i, training = training)
        if self._base and self._global and not self._anchor and self._fusion and self._att:
            basep_o     = self.base_pointnet(flat, training = training)
            globalp_o   = self.global_pointnet(basep_o, training = training) 
            globalp_o   = tf.reshape(globalp_o, [batchSize, timefeatNum, globalp_o.shape[-1]]) 
            g_vec       = self.global_rnn(globalp_o, training = training)
            fusion_i    = g_vec
            fusion_o    = self.fusion_module(fusion_i, training = training)
        if not self._base and self._global and not self._anchor and self._fusion and self._att:
            globalp_o   = self.global_pointnet(flat, training = training) 
            globalp_o   = tf.reshape(globalp_o, [batchSize, timefeatNum, globalp_o.shape[-1]]) 
            g_vec       = self.global_rnn(globalp_o, training = training)
            fusion_i    = g_vec
            fusion_o    = self.fusion_module(fusion_i, training = training)
        if not self._base and self._global and not self._anchor and self._fusion and not self._att:
            globalp_o   = self.global_pointnet(flat, training = training) 
            globalp_o   = tf.reshape(globalp_o, [batchSize, timefeatNum, globalp_o.shape[-1]]) 
            g_vec       = self.global_rnn(globalp_o, training = training)
            fusion_i    = g_vec
            fusion_o    = self.fusion_module(fusion_i, training = training)
        if self._base and self._global and not self._anchor and self._fusion and not self._att:
            basep_o     = self.base_pointnet(flat, training = training)
            globalp_o   = self.global_pointnet(basep_o, training = training)
            globalp_o   = tf.reshape(globalp_o, [batchSize, timefeatNum, globalp_o.shape[-1]])
            g_vec       = self.global_rnn(globalp_o, training = training)
            fusion_i    = g_vec
            fusion_o    = self.fusion_module(fusion_i, training = training)
        return fusion_o

    def compute_loss(self, batch_inputs):
        pred    = self(batch_inputs['input'], training=True)
        gt      = batch_inputs['target']  # [B, T, J, D] assumed
        if self._loss == "mae":
            loss    = tf.reduce_mean(tf.keras.losses.mae(gt, pred))
        if self._loss == "mse":
            loss    = tf.reduce_mean(tf.keras.losses.mse(gt, pred))
        return loss
