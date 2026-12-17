import tensorflow as tf
from tensorflow.keras import layers, Model

# Import submodule classes
from models.large_baseline.anchor       import AnchorModule
from models.large_baseline.base_global  import BasePointNet, GlobalModule
from models.large_baseline.fusion_head  import SimpleKpFusionHead
# Import model configuration
from config.model_large_baseline import model_config


class MmMeshPredictorTF(Model):
    def __init__(self,
                 base_pointnet_cfg: dict,
                 global_module_cfg: dict,
                 anchor_module_cfg: dict,
                 fusion_module_cfg: dict,
                 point_cloud_size: int = 32,
                 frame_len: int = 1,
                 in_channels: int = 6,
                 criterion: str = "mse"):
        super().__init__()
        self.point_cloud_size   = point_cloud_size
        self.in_channels        = in_channels
        self.frame_len          = frame_len
        self.criterion          = criterion
        self.concat_channels    = min(4, in_channels)
        self.base_out_channels  = base_pointnet_cfg['channels'][3] + self.concat_channels

        self.base_pointnet  = BasePointNet(
            channels=base_pointnet_cfg['channels'],
            kernel_size=base_pointnet_cfg['kernel_size'],
            concat_channels=self.concat_channels,
        )
        self.global_module  = GlobalModule(global_module_cfg)
        self.anchor_module  = AnchorModule(anchor_module_cfg)
        self.fusion_module  = SimpleKpFusionHead(channels = fusion_module_cfg['channels'])

    def call(self, input_tensor, training = False):
        """
        batch_inputs: dict containing
            'input_tensor': [B, T, N, C]
            'h0_g', 'c0_g', 'h0_a', 'c0_a': initial RNN states (optional)
        """
        _, T, N, C  = input_tensor.shape 
        B           = tf.shape(input_tensor)[0] 
        
        # Flatten frames + BasePointNet + Global Module + Anchor Module + Fusion Module
        flat            = tf.reshape(input_tensor, tf.concat([[B * T], [N, C]], axis=0))    
        feat_flat       = self.base_pointnet(flat, training = training)                     
        g_vec, g_loc    = self.global_module(feat_flat, 
                                            batch_size = B, 
                                            length_size = T, 
                                            training = training)     
        a_vec           = self.anchor_module(feat_flat, g_loc, 
                                            batch_size = B,    
                                            length_size = T, 
                                            feature_size = self.base_out_channels, 
                                            training = training) 
        x_out           = self.fusion_module(g_vec, a_vec, 
                                            training = training)
        return x_out

    def compute_loss(self, batch_inputs):

        # Training loss must update BatchNorm running statistics.
        pred    = self(batch_inputs['input'], training=True)
        gt      = batch_inputs['target']  

        if self.criterion == "mse":
            return tf.reduce_mean(tf.keras.losses.mse(gt, pred))
        elif self.criterion == "mae" or self.criterion == "l1":
            return tf.reduce_mean(tf.keras.losses.mae(gt, pred))
        else:
            raise NotImplementedError(f"Criterion {self.criterion} not implemented")