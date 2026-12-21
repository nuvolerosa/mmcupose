"""Inference blocks shared by the GF SRNN and two-layer TCN study graphs."""

import tensorflow as tf
from tensorflow.keras import layers

from models.static.blocks.basic_units import TCNBlock


class GlobalSimpleRNN(tf.keras.Model):
    """Extract temporal features with one unrolled 64-unit SRNN."""

    def __init__(self):
        super().__init__()
        self.rnn = layers.SimpleRNN(
            64,
            return_sequences=True,
            return_state=False,
            stateful=False,
            unroll=True,
        )

    def call(self, x, training=False):
        """Return a 64-dimensional feature vector for every frame."""
        return self.rnn(x, training=training)


class GlobalTCN(tf.keras.Model):
    """Extract temporal features with the winning two-layer causal TCN."""

    def __init__(self):
        super().__init__()
        # Receptive field: 1 + (4 - 1) * 1 + (8 - 1) * 4 = 32 frames.
        self.tcn = tf.keras.Sequential([
            TCNBlock(64, kernel_size=4, dilation=1),
            TCNBlock(64, kernel_size=8, dilation=4),
        ])

    def call(self, x, training=False):
        """Preserve the sequence length and return 64 features per frame."""
        return self.tcn(x, training=training)


class GlobalPointNetWOAtt(tf.keras.Model):
    """Encode each frame's points using convolutions and mean pooling."""

    def __init__(self):
        super().__init__()
        self.conv1  = layers.Conv1D(32, 1, activation=None)
        self.bn1    = layers.BatchNormalization()
        self.conv2  = layers.Conv1D(48, 1, activation=None)
        self.bn2    = layers.BatchNormalization()
        self.conv3  = layers.Conv1D(64, 1, activation=None)
        self.bn3    = layers.BatchNormalization()
        self.relu   = layers.ReLU()

    def call(self, x, training=False):
        """Map [frames, points, channels] to [frames, 64]."""
        x = self.relu(self.bn1(self.conv1(x), training=training))
        x = self.relu(self.bn2(self.conv2(x), training=training))
        x = self.relu(self.bn3(self.conv3(x), training=training))
        return tf.reduce_mean(x, axis=1)


class SimpleKpFusionHead(tf.keras.Model):
    """Regress joint XYZ coordinates from temporal features."""

    def __init__(self, njoint: int = 19):
        super().__init__()
        self.fc1    = layers.Dense(128)
        self.fc2    = layers.Dense(njoint * 3)
        self.relu   = layers.ReLU()

    def call(self, x, training=False):
        """Return flattened joint coordinates for each frame."""
        x = self.relu(self.fc1(x))
        return self.fc2(x)
