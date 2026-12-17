import os
import copy
import numpy as np
import tensorflow as tf
from tensorflow.keras import layers, Model
from models.model_design.blocks.basic_units import TCNBlock

# INFO ON SHAPE MEANINGS
# length_size   = 32
# feature_size  = 28 
# lebgth_size = 32
# spatial_volume = 81
# feature_size = 28
# voxel_size = (9, 3, 3)
# groupin_nsamples = 8
# self.apointnet.channels[-1] = 64
# self.avoxel.channels[-1] = 64

# -------------------------
# AnchorPointNet
# -------------------------
class AnchorPointNet(tf.keras.Model):
    def __init__(self):
        super().__init__()
        self.conv1      = layers.Conv1D(32, 1, activation=None)
        self.bn1        = layers.BatchNormalization()
        self.conv2      = layers.Conv1D(48, 1, activation=None)
        self.bn2        = layers.BatchNormalization()
        self.conv3      = layers.Conv1D(64, 1, activation=None)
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
class AnchorVoxelNet_separable(tf.keras.Model):
    def __init__(self, channels=64):
        super().__init__()
        self.channels   = channels

        # Learnable 1D kernels (shared across channels)
        self.wx = self.add_weight(
            shape=(3,), initializer="glorot_uniform", trainable=True, name="wx"
        )
        self.wy = self.add_weight(
            shape=(3,), initializer="glorot_uniform", trainable=True, name="wy"
        )
        self.wz = self.add_weight(
            shape=(3,), initializer="glorot_uniform", trainable=True, name="wz"
        )

        # Channel mixing (cheap)
        self.channel_mlp    = tf.keras.Sequential([
            layers.Dense(channels),
            layers.ReLU(),
        ])

    def call(self, x):
        # x: [B, 9, 3, 3, 64]

        # ---------- X aggregation (9 → 7) ----------
        x0  = x[:, 0:-2, :, :, :]
        x1  = x[:, 1:-1, :, :, :]
        x2  = x[:, 2:  , :, :, :]
        x   = (
            self.wx[0] * x0 +
            self.wx[1] * x1 +
            self.wx[2] * x2
        )  # [B, 7, 3, 3, 64]

        # ---------- Y aggregation (3 → 1) ----------
        y0  = x[:, :, 0:1, :, :]
        y1  = x[:, :, 1:2, :, :]
        y2  = x[:, :, 2:3, :, :]
        x   = (
            self.wy[0] * y0 +
            self.wy[1] * y1 +
            self.wy[2] * y2
        )  # [B, 7, 1, 3, 64]

        # ---------- Z aggregation (3 → 1) ----------
        z0  = x[:, :, :, 0:1, :]
        z1  = x[:, :, :, 1:2, :]
        z2  = x[:, :, :, 2:3, :]
        x   = (
            self.wz[0] * z0 +
            self.wz[1] * z1 +
            self.wz[2] * z2
        )  # [B, 7, 1, 1, 64]

        # ---------- Channel mixing ----------
        x   = tf.reshape(x, [-1, 64])      # [B*7, 64]
        x   = self.channel_mlp(x)
        x   = tf.reshape(x, [-1, 7, 64])   # [B, 7, 64]

        # ---------- Final spatial pooling ----------
        x   = tf.reduce_mean(x, axis=1)    # [B, 64]

        return x


# AnchorLSTM (3 stacked layers, unrolled for MCU / TFLM profiling)
class AnchorLSTM(tf.keras.Model):
    def __init__(self):
        super().__init__()
        # Separate layers (not stacked cells): each unrolls independently on MCU.
        self.lstm1  = layers.LSTM(
            64, return_sequences=True, return_state=False, stateful=False, unroll=True
        )
        self.lstm2  = layers.LSTM(
            64, return_sequences=True, return_state=False, stateful=False, unroll=True
        )
        self.lstm3  = layers.LSTM(
            64, return_sequences=True, return_state=False, stateful=False, unroll=True
        )

    def call(self, x, training=False):
        x   = self.lstm1(x, training=training)
        x   = self.lstm2(x, training=training)
        x   = self.lstm3(x, training=training)
        return x

#AnchorSimpleRNN
class AnchorSimpleRNN(tf.keras.Model):
    def __init__(self):
        super().__init__()
        self.rnn    = layers.SimpleRNN(
            64,
            return_sequences=True,
            return_state=False,
            stateful=False,
            unroll=True
        )

    def call(self, x, training=False):
        return self.rnn(x)

# AnchorTCN
class AnchorTCN(tf.keras.Model):
    def __init__(self):
        super().__init__()

        self.tcn    = tf.keras.Sequential([
            TCNBlock(64, kernel_size=3, dilation=1),
            TCNBlock(64, kernel_size=3, dilation=2),
            TCNBlock(64, kernel_size=3, dilation=4),
        ])

    def call(self, x, training=False):
        return self.tcn(x)


# AnchorModule
class AnchorModule(tf.keras.Model):
    def __init__(self, rnn = 'lstm'):

        super().__init__()
        work_dir                = os.getcwd()
        self.template_points    = np.load(work_dir+'/design_and_train/models/model_design/blocks/template_points.npy') # template_points.shape = (9, 3, 3, 3)
        self.apointnet          = AnchorPointNet()
        self.avoxel             = AnchorVoxelNet_separable()
        if rnn == 'lstm':
            self.arnn   = AnchorLSTM()
        if rnn == 'tcn':
            self.arnn   = AnchorTCN()
        if rnn == 'srnn':
            self.arnn   = AnchorSimpleRNN()

    @staticmethod
    def TFLM_gather_batch_1(params, indices):
        """
        params:  [M, N]
        indices: [M, K]
        returns: [M, K]
        """
        M   = tf.shape(params)[0]
        N   = tf.shape(params)[1]
        K   = tf.shape(indices)[1]
        # Create row offsets
        row_offsets = tf.range(M, dtype=indices.dtype) * N      # [M]
        row_offsets = tf.reshape(row_offsets, [M, 1])           # [M,1]
        row_offsets = tf.tile(row_offsets, [1, K])               # [M,K]
        # Flatten params
        params_flat = tf.reshape(params, [-1])                  # [M*N]
        # Offset indices
        flat_indices    = indices + row_offsets                     # [M,K]
        # Gather
        return tf.gather(params_flat, flat_indices)

    def call(self, x, g_loc, batch_size = 1, training = False):

        # GlobalNet prediction on macro human-pose and -shape: reshape and repeat along axis 1
        g_loc   = tf.reshape(g_loc, (batch_size * 32, 1, 2))          # shape          = (B * 32, 1, 2)
        g_loc   = tf.tile(g_loc, [1, 81, 1])                          # g_loc.shape    = (B * 32, 81, 2)
        # Anchor points: reshape and repeat along axis 1
        anchors = tf.reshape(self.template_points, (1, 81, 3))      # anchors.shape = (1, 81, 3)
        anchors = tf.tile(anchors, [batch_size * 32, 1, 1])         # anchors.shape = (B * 32, 81, 3)
        # Displace the anchors in x and y to find the exact location at that moment
        xy_updated  = anchors[:, :, :2] + g_loc                     # xy_updates.shape = (B * 32, 81, 2)                 
        z_channel   = anchors[:, :, 2:]                             # z_channel.shape = (B * 32, 81, 1)                         
        anchors     = tf.concat([xy_updated, z_channel], axis=-1)   # anchos.shape = (B * 32, 81, 3)

        # group anchors together
        xyz     = x[..., :3] # xyz.shape = (B * 32, 64, 3)
        points  = x[..., 3:]
        # compute idx-es of the closes poonts *************************************************************************
        # 1. Create a tensor of index
        group_idx   = tf.tile(tf.reshape(tf.range(64), [1, 1, 64]), [batch_size * 32, 81, 1])   # group_idx.shape = (B * 32, 81, 64)
        # 2. Compute squared distances [B, S, N]
        anchors_sq  = tf.reduce_sum(tf.square(anchors), axis = -1, keepdims = True)                         # anchors_sq.shape = (B * 32, 81, 1) (x2 + y2 + z2)
        xyz_sq      = tf.transpose(tf.reduce_sum(tf.square(xyz), axis = -1, keepdims = True), [0, 2, 1])    # xyz_sq.shape = (B * 32, 1, 64) (x2 + y2 + z2)   
        cross       = tf.matmul(anchors, xyz, transpose_b=True)                                             # cross.shape = (B * 32, 81, 64)                    
        sqrdists    = tf.maximum((anchors_sq + xyz_sq - 2 * cross), 0)                                      # sqrdists.shape = (B * 32, 81, 64)                             
        # 3. Get the nsample closest points
        _, sort_idx = tf.math.top_k(-sqrdists, k = 8)  # sort_idx.shape = (32, 81, 8)
        # 4. Gather indices using flattened batch
        group_idx_flat  = tf.reshape(group_idx, [(batch_size * 32) * 81, 64])                               # group_idx_flat.shape = (B * 32 * 81, 64)          
        sort_idx_flat   = tf.reshape(sort_idx, [(batch_size * 32) * 81, 8])                                 # sort_idx_flat.shape = (B * 32 * 81, 8)    
        grouped_flat    = self.TFLM_gather_batch_1(group_idx_flat, sort_idx_flat)                           # grouped_flat.shape = (B * 32 * 81, 8) 
        # grouped_flat    = tf.gather(group_idx_flat, sort_idx_flat, batch_dims = 1)                          # grouped_flat.shape = (B * 32 * 81, 8) --> to be changed for TFLM
        idx = tf.reshape(grouped_flat, [(batch_size * 32), 81, 8])                              # group_idx_out .shape = (B * 32, 81, 8) 
        # ***************************************************************************************************************
        # extract the micro clusters of points*************************************************************************** 
        batch_range     = tf.range(batch_size * 32, dtype = idx.dtype)                                          # batc_range.shape = (B * 32, )
        view_shape      = tf.concat([[batch_size * 32], tf.ones([3 - 1], dtype=tf.int32)], axis = 0)            # view_shape.shape = (3, )
        batch_idx       = tf.reshape(batch_range, view_shape)                                                   # batch_idx.shape = (B * 32, 1, 1)
        repeat_shape    = tf.concat([[1], [81, 8]], axis=0)                                                     # repeat_shape.shape = (3, )
        batch_idx       = tf.tile(batch_idx, repeat_shape)                                                      # batch_idx.shape = (B * 32, 81, 8)
        gather_idx      = tf.stack([batch_idx, idx], axis=-1)                                                   # gather_idx  = (32, 81, 8, 2)
        grouped_xyz     = tf.gather_nd(xyz, gather_idx)                                                         # grouped_xyz.shape = (32, 81, 8, 3) --> to be changed for TFLM
        # ***************************************************************************************************************
        anchors_exp         = tf.expand_dims(anchors, axis = 2)
        anchors_rep         = tf.tile(anchors_exp, [1, 1, 8, 1])
        grouped_xyz_norm    = grouped_xyz - anchors_rep
        # extract the micro clusters of points*************************************************************************** 
        grouped_points  = tf.gather_nd(points, gather_idx)
        grouped_points  = tf.concat([anchors_rep, grouped_xyz_norm, grouped_points], axis=-1)               # --> to be changed for TFLM
        # Anchor model
        grouped_points  = tf.reshape(grouped_points, [batch_size * 32 * 81, 8, grouped_points.shape[-1]])  # grouped_points.shape = (2592, 8, 31)
        voxel_points    = self.apointnet(grouped_points)                                 # voxel_points.shape = (2592, 64), attn_weights.shape = (2592, 8, 1)
        voxel_points    = tf.reshape(voxel_points, [batch_size * 32, 9, 3, 3, 64])
        voxel_vec       = self.avoxel(voxel_points)                                      # voxel_vec.shape = (32, 64)
        voxel_vec       = tf.reshape(voxel_vec, [batch_size, 32, 64])                     # voxel_vec.shape = (1, 32, 64)
        a_vec           = self.arnn(voxel_vec)                                            # a_vec.shape = (1, 32, 64)
        return a_vec
