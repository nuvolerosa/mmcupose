import tensorflow as tf
from tensorflow.keras import layers, Model
from models.model_design.blocks.basic_units import TCNBlock

# BasePointNet
class BasePointNet(tf.keras.Model):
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
        # pcd: [1, B, N, 6]
        x   = pcd
        x   = self.relu(self.bn1(self.conv1(x), training=training))
        x   = self.relu(self.bn2(self.conv2(x), training=training))
        x   = self.relu(self.bn3(self.conv3(x), training=training))
        x   = tf.concat([pcd[:, :, :4], x], axis=-1) 
        return x

# GlobalPointNet
class GlobalPointNet(tf.keras.Model):
    def __init__(self, _att = True):
        super().__init__()
        self.conv1  = layers.Conv1D(32, 1, activation=None)
        self.bn1    = layers.BatchNormalization()
        self.conv2  = layers.Conv1D(48, 1, activation=None)
        self.bn2    = layers.BatchNormalization()
        self.conv3  = layers.Conv1D(64, 1, activation=None)
        self.bn3    = layers.BatchNormalization()
        self.relu   = layers.ReLU()

        self._att   = _att
        if self._att:
            self.attn       = layers.Dense(1)
            self.softmax    = layers.Softmax(axis=1)
        
    def call(self, x, training=False):
        x   = self.relu(self.bn1(self.conv1(x), training = training))
        x   = self.relu(self.bn2(self.conv2(x), training = training))
        x   = self.relu(self.bn3(self.conv3(x), training = training))  
        if self._att: 
            attn_weights    = self.softmax(self.attn(x))                      
            seq_features    = tf.reduce_sum(attn_weights * x, axis=1, keepdims=False)    
        if not self._att:
            seq_features    = tf.reduce_mean(x, axis=1)
        return seq_features

# Global LSTM (3 stacked layers, unrolled for MCU / TFLM profiling)
class GlobalLSTMx3(tf.keras.Model):
    def __init__(self, _anchor=True):
        super().__init__()
        # Separate layers (not stacked cells): each unrolls independently on MCU.
        self.lstm1      = layers.LSTM(64, return_sequences=True, return_state=False, stateful=False, unroll=True)
        self.lstm2      = layers.LSTM(64, return_sequences=True, return_state=False, stateful=False, unroll=True)
        self.lstm3      = layers.LSTM(64, return_sequences=True, return_state=False, stateful=False, unroll=True)
        self._anchor    = _anchor
        if self._anchor:
            self.fc1    = layers.Dense(16, activation='relu')
            self.fc2    = layers.Dense(2)

    def call(self, x, training=False):
        x       = self.lstm1(x, training=training)
        x       = self.lstm2(x, training=training)
        x       = self.lstm3(x, training=training)
        g_vec   = x
        if self._anchor:
            x       = self.fc1(x)
            g_loc   = self.fc2(x)
            return g_vec, g_loc
        return g_vec

# Global LSTM (1 layer, unrolled for MCU / TFLM profiling)
class GlobalLSTM(tf.keras.Model):
    def __init__(self, _anchor=True):
        super().__init__()
        # Separate layers (not stacked cells): each unrolls independently on MCU.
        self.lstm1      = layers.LSTM(64, return_sequences=True, return_state=False, stateful=False, unroll=True)
        self._anchor    = _anchor
        if self._anchor:
            self.fc1    = layers.Dense(16, activation='relu')
            self.fc2    = layers.Dense(2)

    def call(self, x, training=False):
        x       = self.lstm1(x, training=training)
        g_vec   = x
        if self._anchor:
            x       = self.fc1(x)
            g_loc   = self.fc2(x)
            return g_vec, g_loc
        return g_vec

# GlobalSimpleRNN x3 (unrolled for MCU / TFLM profiling)
class GlobalSimpleRNNx3(tf.keras.Model):
    def __init__(self, _anchor=True):
        super().__init__()
        self.rnn1       = layers.SimpleRNN(64, return_sequences=True, return_state=False, stateful=False, unroll=True)
        self.rnn2       = layers.SimpleRNN(64, return_sequences=True, return_state=False, stateful=False, unroll=True)
        self.rnn3       = layers.SimpleRNN(64, return_sequences=True, return_state=False, stateful=False, unroll=True)
        self._anchor    = _anchor
        if self._anchor:
            self.fc1    = layers.Dense(16, activation='relu')
            self.fc2    = layers.Dense(2)

    def call(self, x, training=False):
        x       = self.rnn1(x, training=training)
        x       = self.rnn2(x, training=training)
        x       = self.rnn3(x, training=training)
        g_vec   = x
        if self._anchor:
            x       = self.fc1(x)
            g_loc   = self.fc2(x)
            return g_vec, g_loc
        return g_vec


# GlobalSimpleRNN (1 layer)
class GlobalSimpleRNN(tf.keras.Model):
    def __init__(self, _anchor=True):
        super().__init__()
        self.rnn1       = layers.SimpleRNN(
            64,
            return_sequences=True,
            return_state=False,
            stateful=False,
            unroll=True
        )
        self._anchor    = _anchor
        if self._anchor:
            self.fc1    = layers.Dense(16, activation='relu')
            self.fc2    = layers.Dense(2)

    def call(self, x, training=False):
        x       = self.rnn1(x, training=training)
        g_vec   = x
        if self._anchor:
            x       = self.fc1(x)
            g_loc   = self.fc2(x)
            return g_vec, g_loc
        return g_vec

# GlobalTCN
class GlobalTCN(tf.keras.Model):
    def __init__(self, _anchor = True):
        super().__init__()

        # Two causal convolutions cover 32 consecutive temporal positions:
        # RF = 1 + (4 - 1) * 1 + (8 - 1) * 4 = 32.
        self.tcn        = tf.keras.Sequential([
            TCNBlock(64, kernel_size=4, dilation=1),
            TCNBlock(64, kernel_size=8, dilation=4),
        ])
        self._anchor    = _anchor
        if self._anchor:
            self.fc1    = layers.Dense(16, activation="relu")
            self.fc2    = layers.Dense(2)

    def call(self, x):
        x       = self.tcn(x)     # (B, T, 64)
        g_vec   = x
        if self._anchor:
            x       = self.fc1(x)
            g_loc   = self.fc2(x)
            return g_vec, g_loc
        else:
            return g_vec

# FusionHead
class FusionHead(tf.keras.Model):
    def __init__(self, njoint=19):
        super().__init__()

        self.fc1    = layers.Dense(128)
        self.fc2    = layers.Dense(njoint*3)
        self.relu   = layers.ReLU()
    
    def call(self, x):
        x   = self.relu(self.fc1(x))
        x   = self.fc2(x)
        return x