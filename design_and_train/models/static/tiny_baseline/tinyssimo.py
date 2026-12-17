"""Fixed batch-one tiny-baseline graph with concrete reshape dimensions for TFLM."""

import tensorflow as tf
from tensorflow import keras


# TFLM requires fully concrete reshape shapes (no -1). Inference always uses B=1.
class MergeBatchTime(keras.layers.Layer):
    """(1, T, N, C) -> (T, N, C, 1) for a shared per-frame CNN."""

    def call(self, inputs):
        t   = int(inputs.shape[1])
        n   = int(inputs.shape[2])
        c   = int(inputs.shape[3])
        x   = tf.expand_dims(inputs, axis=-1)
        return tf.reshape(x, (t, n, c, 1))


class MergeBatchTime1D(keras.layers.Layer):
    """(1, T, F) -> (T, F) for a shared per-timestep MLP."""

    def call(self, inputs):
        t   = int(inputs.shape[1])
        f   = int(inputs.shape[2])
        return tf.reshape(inputs, (t, f))


class SplitBatchTime(keras.layers.Layer):
    """(T, F) -> (1, T, F)."""

    def __init__(self, num_frames: int, **kwargs):
        super().__init__(**kwargs)
        self.num_frames = num_frames

    def call(self, inputs):
        f   = int(inputs.shape[1])
        return tf.reshape(inputs, (1, self.num_frames, f))

    def get_config(self):
        config  = super().get_config()
        config.update({"num_frames": self.num_frames})
        return config


# CONVOLUTIONAL NEURAL NETWORK
def get_cnn(frame_shape: tuple) -> keras.Model:
    """Build the shared per-frame convolutional feature encoder."""
    cnn_inp = keras.layers.Input(shape=frame_shape)
    cnn_x   = tf.keras.layers.Conv2D(16, (5, 5), padding='same', activation='relu')(cnn_inp)
    cnn_x   = tf.keras.layers.BatchNormalization()(cnn_x)
    cnn_x   = tf.keras.layers.Dropout(0.1)(cnn_x)

    cnn_x   = tf.keras.layers.Conv2D(24, (3, 3), padding='same', groups=1, activation='relu')(cnn_x)
    cnn_x   = tf.keras.layers.BatchNormalization()(cnn_x)
    cnn_x   = tf.keras.layers.Dropout(0.1)(cnn_x)
    cnn_x   = tf.keras.layers.MaxPooling2D(pool_size=(2, 2))(cnn_x)

    cnn_x   = tf.keras.layers.Conv2D(16, (3, 3), padding='same', groups=1, activation='relu')(cnn_x)
    cnn_x   = tf.keras.layers.BatchNormalization()(cnn_x)
    cnn_out = tf.keras.layers.Flatten()(cnn_x)

    return keras.Model(inputs=cnn_inp, outputs=cnn_out, name='cnn')


# TEMPORAL CONVOLUTIONAL NETWORK
def get_tcn(inp_shape: tuple) -> keras.Model:
    """Build four residual causal blocks with dilations 1, 2, 4, and 8."""
    tcn_inp = keras.layers.Input(shape=inp_shape)

    if (inp_shape[-1] != 16):
        temp_block_input    = tf.keras.layers.Conv1D(16,
                                                  1,
                                                  groups=1,
                                                  padding='valid',
                                                  name='adapt_conv')(tcn_inp)
        temp_block_input    = tf.keras.layers.Dropout(0.1)(temp_block_input)
    else:
        temp_block_input    = tcn_inp

    # TEMPORAL BLOCK 1
    k                   = 2
    d                   = 1
    padding             = (k - 1) * d
    out                 = tf.keras.layers.Conv1D(16,
                                 k,
                                 groups=1,
                                 padding='causal',
                                 dilation_rate=d,
                                 name='conv1',
                                 activation='relu')(temp_block_input)
    temp_block_input    = tf.keras.layers.Add()([temp_block_input, out])
    temp_block_input    = tf.keras.layers.Dropout(0.1)(temp_block_input)

    # TEMPORAL BLOCK 2
    k                   = 2
    d                   = 2
    padding             = (k - 1) * d
    out                 = tf.keras.layers.Conv1D(16,
                                 k,
                                 groups=1,
                                 padding='causal',
                                 dilation_rate=d,
                                 name='conv2',
                                 activation='relu')(temp_block_input)
    temp_block_input    = tf.keras.layers.Add()([temp_block_input, out])
    temp_block_input    = tf.keras.layers.Dropout(0.1)(temp_block_input)

    # TEMPORAL BLOCK 3
    k                   = 2
    d                   = 4
    padding             = (k - 1) * d
    out                 = tf.keras.layers.Conv1D(16,
                                 k,
                                 groups=1,
                                 padding='causal',
                                 dilation_rate=d,
                                 name='conv3',
                                 activation='relu')(temp_block_input)
    temp_block_input    = tf.keras.layers.Add()([temp_block_input, out])
    temp_block_input    = tf.keras.layers.Dropout(0.1)(temp_block_input)

    # TEMPORAL BLOCK 4
    k                   = 2
    d                   = 8
    padding             = (k - 1) * d
    out                 = tf.keras.layers.Conv1D(16,
                                 k,
                                 groups=1,
                                 padding='causal',
                                 data_format='channels_last',
                                 dilation_rate=d,
                                 activation='relu',
                                 name='conv4')(temp_block_input)
    temp_block_input    = tf.keras.layers.Add()([temp_block_input, out])
    temp_block_input    = tf.keras.layers.Dropout(0.1)(temp_block_input)

    return keras.Model(inputs=tcn_inp, outputs=temp_block_input, name='tcn')


def get_regression_head(input_shape: tuple, num_outputs: int) -> keras.Model:
    """Shared MLP head: (feat,) -> (num_outputs,)."""
    out = reg_inp = keras.layers.Input(input_shape, name='regression_in')

    for u in (32, 32):
        out = keras.layers.Dense(u, activation='relu')(out)
        out = keras.layers.Dropout(0.1)(out)

    out = keras.layers.Dense(num_outputs, activation=None, name='regression_out')(out)
    return keras.Model(reg_inp, out, name='regression_head')


def get_tinyssimonn(input_shape: tuple, num_outputs: int) -> keras.Model:
    """Build the fixed batch-one tiny-baseline graph for static conversion."""
    inp                                     = tf.keras.Input(input_shape, name='tinyssimonn_in')
    num_frames, num_points, num_channels    = input_shape

    cnn             = get_cnn((num_points, num_channels, 1), )
    cnn_feat_dim    = cnn.output.shape[-1]

    # Merge batch+time, run CNN once, split back: (1, T, N, C) -> (1, T, features).
    x           = MergeBatchTime(name='merge_batch_time')(inp)
    x           = cnn(x)
    features    = SplitBatchTime(num_frames, name='split_batch_time')(x)

    tcn     = get_tcn((num_frames, cnn_feat_dim))
    tcn_out = tcn(features)

    regression_head = get_regression_head((tcn.output.shape[-1], ), num_outputs)
    # Merge batch+time, run MLP once, split back: (1, T, features) -> (1, T, num_outputs).
    x   = MergeBatchTime1D(name='merge_batch_time_reg')(tcn_out)
    x   = regression_head(x)
    out = SplitBatchTime(num_frames, name='split_batch_time_reg')(x)

    return keras.Model(inputs=inp, outputs=out, name='full')
