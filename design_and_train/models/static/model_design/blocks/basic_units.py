"""Causal temporal convolution block used by the static TCN."""

import tensorflow as tf
from tensorflow.keras import layers


class TCNBlock(tf.keras.layers.Layer):
    """Apply a causal temporal convolution followed by ReLU."""

    def __init__(self, filters, kernel_size, dilation):
        super().__init__()
        self.conv   = layers.Conv1D(filters, kernel_size, padding="causal", dilation_rate=dilation)
        self.relu   = layers.ReLU()

    def call(self, x):
        """Preserve the sequence length while applying the causal convolution."""
        return self.relu(self.conv(x))
