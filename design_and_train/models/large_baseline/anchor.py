import copy
import numpy as np
import tensorflow as tf
from tensorflow.keras import layers, Model

from models.large_baseline.utils import point_ball_set, index_points

# -------------------------
# AnchorPointNet
# -------------------------
class AnchorPointNet(tf.keras.Model):
    def __init__(self, channels=[31, 32, 48, 64], kernel_size=1):
        super().__init__()
        self.channels       = channels
        self.kernel_size    = kernel_size
        
        self.conv1      = layers.Conv1D(channels[1], kernel_size, activation=None)
        self.bn1        = layers.BatchNormalization()
        self.conv2      = layers.Conv1D(channels[2], kernel_size, activation=None)
        self.bn2        = layers.BatchNormalization()
        self.conv3      = layers.Conv1D(channels[3], kernel_size, activation=None)
        self.bn3        = layers.BatchNormalization()
        self.relu       = layers.ReLU()
        self.attn       = layers.Dense(1)
        self.softmax    = layers.Softmax(axis=1)

    def call(self, x, training=False):
        # x: [B, N, C]
        x               = self.relu(self.bn1(self.conv1(x), training=training))
        x               = self.relu(self.bn2(self.conv2(x), training=training))
        x               = self.relu(self.bn3(self.conv3(x), training=training))
        attn_weights    = self.softmax(self.attn(x))  # [B, N, 1]
        attn_vec        = tf.reduce_sum(attn_weights * x, axis=1)  # [B, C]
        return attn_vec

# -------------------------
# AnchorVoxelNet
# -------------------------
class AnchorVoxelNet(tf.keras.Model):
    def __init__(self, channels=[64, 96, 128, 64], kernel_sizes=[(3,3,3), (5,1,1), (3,1,1)]):
        super().__init__()
        self.channels       = channels
        self.kernel_sizes   = kernel_sizes

        self.conv1  = layers.Conv3D(channels[1], kernel_sizes[0], padding='valid', activation=None)
        self.bn1    = layers.BatchNormalization()
        self.relu1  = layers.ReLU()
        self.conv2  = layers.Conv3D(channels[2], kernel_sizes[1], padding='valid', activation=None)
        self.bn2    = layers.BatchNormalization()
        self.relu2  = layers.ReLU()
        self.conv3  = layers.Conv3D(channels[3], kernel_sizes[2], padding='valid', activation=None)
        self.bn3    = layers.BatchNormalization()
        self.relu3  = layers.ReLU()

    def call(self, x, training=False):
        # x: [B, D, H, W, C_in]
        # Conv1,2,3
        x   = self.relu1(self.bn1(self.conv1(x), training = training))
        x   = self.relu2(self.bn2(self.conv2(x), training = training))
        x   = self.relu3(self.bn3(self.conv3(x), training = training))
        # Flatten all spatial dimensions
        batch_size  = tf.shape(x)[0]
        x           = tf.reshape(x, [batch_size, -1])  # shape: [B, channels[-1]] if spatial dims are 1
        return x

# -------------------------
# AnchorRNN
# -------------------------
class AnchorRNN(tf.keras.Model):
    def __init__(self, 
                 input_size = 64, 
                 hidden_size = 64, 
                 num_layers = 3, 
                 dropout = 0.1):
        super().__init__()
        self.lstm_layers    = []
        for i in range(num_layers): 
            lstm_layer  = layers.LSTM(hidden_size, return_sequences = True, dropout = dropout)
            self.lstm_layers.append(lstm_layer)
    def call(self, x, training = False):
        # # Compute LSTM stack
        for lstm in self.lstm_layers:
            x   = lstm(x, training = training)
        return x

# -------------------------
# AnchorModule
# -------------------------
class AnchorModule(tf.keras.Model):
    def __init__(self, anchor_module_cfg):

        super().__init__()
        self.grouping_nsample   = anchor_module_cfg['anchor_cfg']['grouping_nsample']
        self.template_points    = self._init_anchors( xyz_range     = anchor_module_cfg['anchor_cfg']['xyz_range'],
                                                      xyz_interval  = anchor_module_cfg['anchor_cfg']['xyz_interval']) # (9 m, 3 m, 3 m, 3)                                            
        # self.template_points  = tf.convert_to_tensor(self.template_points, dtype=tf.float32)
        self.voxel_size     = self.template_points.shape[:3]    # (9, 3, 3) m
        self.spatial_volume = np.prod(self.voxel_size)          # 81 m3         

        self.apointnet  = AnchorPointNet(channels           = anchor_module_cfg['anchor_pointnet_cfg']['channels'],
                                         kernel_size        = anchor_module_cfg['anchor_pointnet_cfg']['kernel_size'])
        self.avoxel     = AnchorVoxelNet(channels           = anchor_module_cfg['anchor_voxelnet_cfg']['channels'],
                                         kernel_sizes       = anchor_module_cfg['anchor_voxelnet_cfg']['kernel_sizes'])
        self.arnn       = AnchorRNN(input_size              = anchor_module_cfg['anchor_rnn_cfg']['input_size'],
                                    hidden_size             = anchor_module_cfg['anchor_rnn_cfg']['hidden_size'],
                                    num_layers              = anchor_module_cfg['anchor_rnn_cfg']['num_layers'],
                                    dropout                 = anchor_module_cfg['anchor_rnn_cfg']['dropout'])
    @staticmethod
    def _init_anchors(xyz_range: list[float] = [-0.3, -0.3, -0.3, 0.3, 0.3, 2.1], xyz_interval: list[float] = [0.3, 0.3, 0.3]):
        x_min, y_min, z_min, x_max, y_max, z_max    = xyz_range
        x_voxel_size                                = int(round((x_max - x_min) / xyz_interval[0]) + 1)
        y_voxel_size                                = int(round((y_max - y_min) / xyz_interval[1]) + 1)
        z_voxel_size                                = int(round((z_max - z_min) / xyz_interval[2]) + 1)
        centroids                                   = np.zeros((z_voxel_size, y_voxel_size, x_voxel_size, 3), dtype=np.float32)
        for z_no in range(z_voxel_size):
            for y_no in range(y_voxel_size):
                for x_no in range(x_voxel_size):
                    lx                              = x_min + x_no * xyz_interval[0]
                    ly                              = y_min + y_no * xyz_interval[1]
                    lz                              = z_min + z_no * xyz_interval[2]
                    centroids[z_no, y_no, x_no, 0]  = lx
                    centroids[z_no, y_no, x_no, 1]  = ly
                    centroids[z_no, y_no, x_no, 2]  = lz
        return centroids

    @staticmethod
    def _group_anchors(anchors, nsample, xyz, points, batch_size):

        """
        anchors: [B, S, 3]
        xyz: [B, N, 3]
        points: [B, N, D] (features)
        returns new_points: [B, S, nsample, 3+3+D] where we concat:
           grouped_anchors (anchor coords), grouped_xyz_norm (xyz - anchor), grouped_points (features)
        """
        B, N, C = xyz.shape
        _, S, _ = anchors.shape

        idx                 = point_ball_set(nsample, xyz, anchors)
        grouped_xyz         = index_points(xyz, idx)                                                
        anchors_exp         = tf.expand_dims(anchors, axis=2)                                       # [B, npoints, nsamples, C]
        anchors_rep         = tf.tile(anchors_exp, [1, 1, nsample, 1])                              
        grouped_xyz_norm    = grouped_xyz - anchors_rep                                        # grouped_xyz_norm.shape = (4096, 81, 8, 3)
        grouped_points      = index_points(points, idx)                                          
        new_points          = tf.concat([anchors_rep, grouped_xyz_norm, grouped_points], axis=-1)    # [B, npoint, nsample, C+C+D], new_points.shape = (4096, 81, 8, 31)
        return new_points

    def call(self, x, g_loc, batch_size = 1, length_size = 32, feature_size = 28, training = False):

        # Reshape and repeat along axis 1
        g_loc   = tf.reshape(g_loc, (batch_size * length_size, 1, 2)) 
        g_loc   = tf.tile(g_loc, [1, self.spatial_volume, 1]) # g_loc.shape = (length_size, 81, 2)
        # Reshape and repeat along axis 0
        anchors = tf.reshape(self.template_points, (1, self.spatial_volume, 3))
        anchors = tf.tile(anchors, [batch_size * length_size, 1, 1]) # anchors.shape = (length_size, 81, 3)
        # not sure what it is doing here
        xy_updated  = anchors[:, :, :2] + g_loc            # updated x,y
        z_channel   = anchors[:, :, 2:]                    # unchanged z
        anchors     = tf.concat([xy_updated, z_channel], axis=-1)   # anchos.shape = (32, 81, 3)
        # group anchors together
        grouped_points  = self._group_anchors(anchors, 
                                             self.grouping_nsample, 
                                             xyz        = x[..., :3], 
                                             points     = x[..., 3:],
                                             batch_size = batch_size) # xyz.shape = (32, 64, 3), points.shape = (32, 64, 25)
        # grouped.points.shape = (32, 81, 8, 31)
        
        grouped_points  = tf.reshape(grouped_points, 
                                    [batch_size * length_size * self.spatial_volume, self.grouping_nsample, 3 + feature_size]) # grouped_points.shape = (2592, 8, 31)
        voxel_points    = self.apointnet(grouped_points) # voxel_points.shape = (2592, 64), attn_weights.shape = (2592, 8, 1)
        voxel_points    = tf.reshape(voxel_points,
                                  [batch_size * length_size, self.voxel_size[0], self.voxel_size[1], self.voxel_size[2], self.apointnet.channels[-1]])
        voxel_vec       = self.avoxel(voxel_points) # voxel_vec.shape = (32, 64)
        voxel_vec       = tf.reshape(voxel_vec, [batch_size, length_size, self.avoxel.channels[-1]]) # voxel_vec.shape = (1, 32, 64)
        a_vec           = self.arnn(voxel_vec) # a_vec.shape = (1, 32, 64)

        return a_vec