import tensorflow as tf
from tensorflow.keras import layers, Model

class TCNBlock(tf.keras.layers.Layer):
    def __init__(self, filters, kernel_size, dilation):
        super().__init__()
        self.conv   = layers.Conv1D(
            filters,
            kernel_size,
            padding="causal",
            dilation_rate=dilation
        )
        self.relu   = layers.ReLU()

    def call(self, x):
        return self.relu(self.conv(x))
