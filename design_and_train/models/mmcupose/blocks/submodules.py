"""PointNet, temporal, and regression blocks used by the mmcupose SRNN."""

import tensorflow as tf
from tensorflow.keras import layers


class BasePointNet(tf.keras.Model):
    """Encode each point and retain its first four input channels."""

    def __init__(self):
        super().__init__()
        self.conv1  = layers.Conv1D(8, 1, activation=None)
        self.bn1    = layers.BatchNormalization()
        self.conv2  = layers.Conv1D(16, 1, activation=None)
        self.bn2    = layers.BatchNormalization()
        self.conv3  = layers.Conv1D(24, 1, activation=None)
        self.bn3    = layers.BatchNormalization()
        self.relu   = layers.ReLU()

    def call(self, pcd, training=False):
        """Encode [batch * frames, points, channels] independently per point."""
        x   = self.relu(self.bn1(self.conv1(pcd), training=training))
        x   = self.relu(self.bn2(self.conv2(x), training=training))
        x   = self.relu(self.bn3(self.conv3(x), training=training))
        return tf.concat([pcd[:, :, :4], x], axis=-1)


class GlobalPointNet(tf.keras.Model):
    """Aggregate point features by mean pooling, without attention."""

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
        """Return one 64-feature vector for each frame."""
        x   = self.relu(self.bn1(self.conv1(x), training=training))
        x   = self.relu(self.bn2(self.conv2(x), training=training))
        x   = self.relu(self.bn3(self.conv3(x), training=training))
        return tf.reduce_mean(x, axis=1)


class GlobalSimpleRNN(tf.keras.Model):
    """Process the frame sequence with one unrolled, 64-unit SimpleRNN."""

    def __init__(self):
        super().__init__()
        self.rnn1   = layers.SimpleRNN(
            64, return_sequences=True, return_state=False,
            stateful=False, unroll=True,
        )

    def call(self, x, training=False):
        """Return a temporal feature vector for every frame."""
        return self.rnn1(x, training=training)


class FusionHead(tf.keras.Model):
    """Regress the selected joints' XYZ coordinates from temporal features."""

    def __init__(self, njoint=19):
        super().__init__()
        self.fc1    = layers.Dense(128)
        self.fc2    = layers.Dense(njoint * 3)
        self.relu   = layers.ReLU()

    def call(self, x):
        """Return flattened joint coordinates for each frame."""
        return self.fc2(self.relu(self.fc1(x)))
