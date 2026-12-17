"""PointNet, temporal, and regression blocks for static model-design graphs."""

import tensorflow as tf
from tensorflow.keras import layers
from models.static.model_design.blocks.basic_units import TCNBlock


# BasePointNet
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
        # pcd: [frames, points, input channels]
        """Map [frames, points, channels] to point features plus raw channels."""
        x   = pcd
        x   = self.relu(self.bn1(self.conv1(x), training=training))
        x   = self.relu(self.bn2(self.conv2(x), training=training))
        x   = self.relu(self.bn3(self.conv3(x), training=training))
        x   = tf.concat([pcd[:, :, :4], x], axis=-1)
        return x


# GlobalLSTM (3 stacked unrolled layers)
class GlobalLSTMx3(tf.keras.Model):
    """Three unrolled LSTMs with an optional XY anchor-location head."""

    def __init__(self, _anchor: bool = False):
        super().__init__()
        self.lstm1      = layers.LSTM(64,
                                 return_sequences=True,
                                 return_state=False,
                                 stateful=False,
                                 unroll=True)
        self.lstm2      = layers.LSTM(64,
                                 return_sequences=True,
                                 return_state=False,
                                 stateful=False,
                                 unroll=True)
        self.lstm3      = layers.LSTM(64,
                                 return_sequences=True,
                                 return_state=False,
                                 stateful=False,
                                 unroll=True)
        self._anchor    = _anchor
        if self._anchor:
            self.fc1    = layers.Dense(16, activation="relu")
            self.fc2    = layers.Dense(2)

    def call(self, x, training=False):
        """Return temporal features and, when enabled, XY anchor locations."""
        x       = self.lstm1(x, training=training)
        x       = self.lstm2(x, training=training)
        x       = self.lstm3(x, training=training)
        g_vec   = x
        if self._anchor:
            x       = self.fc1(x)
            g_loc   = self.fc2(x)
            return g_vec, g_loc
        return g_vec


# GlobalLSTM
class GlobalLSTM(tf.keras.Model):
    """One unrolled 64-unit LSTM returning a feature vector for every frame."""

    def __init__(self):
        super().__init__()
        self.lstm   = layers.LSTM(64,
                                return_sequences=True,
                                return_state=False,
                                stateful=False,
                                unroll=True)

    def call(self, x, training=False):
        """Map [batch, frames, 64] to [batch, frames, 64]."""
        x       = self.lstm(x, training=training)
        g_vec   = x
        return g_vec


# GlobalSimpleRNN
class GlobalSimpleRNN(tf.keras.Model):
    """One unrolled 64-unit SimpleRNN returning every frame."""

    def __init__(self):
        super().__init__()
        self.rnn    = layers.SimpleRNN(64,
                                    return_sequences=True,
                                    return_state=False,
                                    stateful=False,
                                    unroll=True)

    def call(self, x, training=False):
        """Map [batch, frames, 64] to [batch, frames, 64]."""
        g_vec   = self.rnn(x, training=training)
        return g_vec


# GlobalTCN
class GlobalTCN(tf.keras.Model):
    """Two causal convolutions with kernels 4 and 8 and dilations 1 and 4."""

    def __init__(self):
        super().__init__()

        self.tcn    = tf.keras.Sequential([
            TCNBlock(64, kernel_size=4, dilation=1),
            TCNBlock(64, kernel_size=8, dilation=4),
        ])

    def call(self, x, training=False):
        """Return a causal temporal feature vector for every frame."""
        g_vec   = self.tcn(x, training=training)
        return g_vec


# GlobalPointNet
class GlobalPointNet(tf.keras.Model):
    """Encode points and aggregate each frame with learned attention."""

    def __init__(self):
        super().__init__()
        self.conv1  = layers.Conv1D(32, 1, activation=None)
        self.bn1    = layers.BatchNormalization()
        self.conv2  = layers.Conv1D(48, 1, activation=None)
        self.bn2    = layers.BatchNormalization()
        self.conv3  = layers.Conv1D(64, 1, activation=None)
        self.bn3    = layers.BatchNormalization()
        self.relu   = layers.ReLU()

        self.attn       = layers.Dense(1)
        self.softmax    = layers.Softmax(axis=1)

    def call(self, x, training=False):
        """Attention-pool point features into one 64-feature vector per frame."""
        x               = self.relu(self.bn1(self.conv1(x), training=training))
        x               = self.relu(self.bn2(self.conv2(x), training=training))
        x               = self.relu(self.bn3(self.conv3(x), training=training))
        attn_weights    = self.softmax(self.attn(x))
        attn_vec        = tf.reduce_sum(attn_weights * x, axis=1, keepdims=False)
        return attn_vec


class GlobalPointNetWOAtt(tf.keras.Model):
    """Encode points and aggregate each frame with mean pooling."""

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
        """Mean-pool point features into one 64-feature vector per frame."""
        x               = self.relu(self.bn1(self.conv1(x), training=training))
        x               = self.relu(self.bn2(self.conv2(x), training=training))
        x               = self.relu(self.bn3(self.conv3(x), training=training))
        seq_features    = tf.reduce_mean(x, axis=1)
        return seq_features


# FusionHead
class SimpleKpFusionHead(tf.keras.Model):
    """Regress flattened joint coordinates from temporal features."""

    def __init__(self, njoint: int = 19):
        super().__init__()

        self.fc1    = layers.Dense(128)
        self.fc2    = layers.Dense(njoint * 3)
        self.relu   = layers.ReLU()

    def call(self, x, training=False):
        """Map each frame to the selected joints' flattened XYZ coordinates."""
        x   = self.relu(self.fc1(x, training=training))
        x   = self.fc2(x)
        return x
