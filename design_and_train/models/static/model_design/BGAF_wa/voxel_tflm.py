"""TFLM-safe AnchorVoxelNet (no 5D STRIDED_SLICE; max rank 3 in sliding windows)."""

import tensorflow as tf
from tensorflow.keras import layers


class AnchorVoxelNet_separable_tflm(tf.keras.Model):
    """Same math as ``AnchorVoxelNet_separable``, reshaped to rank <= 3 per step."""

    def __init__(self, channels=64):
        super().__init__()
        self.channels       = channels
        self.wx             = self.add_weight(shape=(3, ),
                                  initializer="glorot_uniform",
                                  trainable=True,
                                  name="wx")
        self.wy             = self.add_weight(shape=(3, ),
                                  initializer="glorot_uniform",
                                  trainable=True,
                                  name="wy")
        self.wz             = self.add_weight(shape=(3, ),
                                  initializer="glorot_uniform",
                                  trainable=True,
                                  name="wz")
        self.channel_mlp    = tf.keras.Sequential([
            layers.Dense(channels),
            layers.ReLU(),
        ])

    @staticmethod
    def _conv1d_valid(x, w):
        """x [N, L, C], w (3,) -> [N, L-2, C] via weighted length-3 window."""
        x0  = x[:, :-2, :]
        x1  = x[:, 1:-1, :]
        x2  = x[:, 2:, :]
        return w[0] * x0 + w[1] * x1 + w[2] * x2

    def call(self, x, training=False):
        # x: [B, 9, 3, 3, C]
        """Aggregate [frames, 9, 3, 3, channels] voxels into frame features."""
        b   = tf.shape(x)[0]
        c   = x.shape[-1]

        x   = tf.reshape(x, [b, 9, 3 * 3 * c])
        x   = self._conv1d_valid(x, self.wx)  # [B, 7, 3*3*C]

        x   = tf.reshape(x, [b * 7, 3, 3 * c])
        x   = self._conv1d_valid(x, self.wy)  # [B*7, 1, 3*C]

        x   = tf.reshape(x, [b * 7, 3, c])
        x   = self._conv1d_valid(x, self.wz)  # [B*7, 1, C]

        x   = tf.reshape(x, [b, 7, c])
        x   = tf.reshape(x, [b * 7, c])
        x   = self.channel_mlp(x, training=training)
        x   = tf.reshape(x, [b, 7, self.channels])
        return tf.reduce_mean(x, axis=1)
