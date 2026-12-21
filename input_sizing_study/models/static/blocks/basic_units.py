"""Basic layers used by the static input-sizing study models."""

import tensorflow as tf
from tensorflow.keras import layers


class TCNBlock(tf.keras.layers.Layer):
    """Apply a causal dilated convolution followed by ReLU."""

    def __init__(self, filters, kernel_size, dilation):
        super().__init__()
        self.conv = layers.Conv1D(
            filters,
            kernel_size,
            padding="causal",
            dilation_rate=dilation,
        )
        self.relu = layers.ReLU()

    def call(self, x, training=False):
        """Preserve the temporal dimension of the input sequence."""
        return self.relu(self.conv(x))
