"""Static-shape anchor head (B=1, T=32) for BGAF_wa export."""

import os

import numpy as np
import tensorflow as tf

from design_and_train.models.model_design.blocks.anchor_module import (
    AnchorLSTM,
    AnchorPointNet,
    AnchorSimpleRNN,
    AnchorTCN,
)
from design_and_train.models.static.model_design.BGAF_wa.voxel_tflm import AnchorVoxelNet_separable_tflm
from design_and_train.models.static.model_design.BGAF_wa.utils import (
    FRAME_LEN,
    GROUP_NSAMPLE,
    gather_points_batch,
    point_ball_set_topk,
)


class AnchorModuleStatic(tf.keras.Model):
    """Same graph as the model-design AnchorModule with fixed batch/time and TFLM-friendly gathers."""

    def __init__(self, rnn: str = "lstm"):
        super().__init__()
        template_path           = os.path.join(
            os.path.dirname(__file__),
            "..",
            "..",
            "..",
            "model_design",
            "blocks",
            "template_points.npy",
        )
        self.template_points    = np.load(os.path.normpath(template_path))
        self.spatial_volume     = int(np.prod(self.template_points.shape[:3]))
        self.apointnet          = AnchorPointNet()
        self.avoxel             = AnchorVoxelNet_separable_tflm()
        if rnn == "lstm":
            self.arnn   = AnchorLSTM()
        elif rnn == "tcn":
            self.arnn   = AnchorTCN()
        elif rnn == "srnn":
            self.arnn   = AnchorSimpleRNN()
        else:
            raise ValueError(f"Unknown anchor rnn: {rnn}")

    def call(self, x, g_loc, feature_size=28, training=False):
        batch_frames    = FRAME_LEN

        g_loc   = tf.reshape(g_loc, (batch_frames, 1, 2))
        g_loc   = tf.tile(g_loc, [1, self.spatial_volume, 1])

        anchors     = tf.reshape(self.template_points, (1, self.spatial_volume, 3))
        anchors     = tf.tile(anchors, [batch_frames, 1, 1])
        xy_updated  = anchors[:, :, :2] + g_loc
        anchors     = tf.concat([xy_updated, anchors[:, :, 2:]], axis=-1)

        xyz                 = x[..., :3]
        points              = x[..., 3:]
        idx                 = point_ball_set_topk(GROUP_NSAMPLE, xyz, anchors, batch_frames)
        grouped_xyz         = gather_points_batch(xyz, idx, batch_frames)
        anchors_exp         = tf.expand_dims(anchors, axis=2)
        anchors_rep         = tf.tile(anchors_exp, [1, 1, GROUP_NSAMPLE, 1])
        grouped_xyz_norm    = grouped_xyz - anchors_rep
        grouped_points      = gather_points_batch(points, idx, batch_frames)
        grouped_points      = tf.concat([anchors_rep, grouped_xyz_norm, grouped_points], axis=-1)

        grouped_points  = tf.reshape(
            grouped_points,
            [
                batch_frames * self.spatial_volume,
                GROUP_NSAMPLE,
                3 + feature_size,
            ],
        )
        voxel_points    = self.apointnet(grouped_points, training=training)
        voxel_points    = tf.reshape(
            voxel_points,
            [
                batch_frames,
                self.template_points.shape[0],
                self.template_points.shape[1],
                self.template_points.shape[2],
                64,
            ],
        )
        voxel_vec       = self.avoxel(voxel_points)
        voxel_vec       = tf.reshape(voxel_vec, [1, FRAME_LEN, 64])
        return self.arnn(voxel_vec, training=training)
