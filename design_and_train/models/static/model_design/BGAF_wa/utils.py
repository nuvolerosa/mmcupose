"""TFLM-friendly grouping ops for static model-design/bgaf models (B=1, T=32)."""

import tensorflow as tf

FRAME_LEN       = 32
NUM_POINTS      = 64
NUM_ANCHORS     = 81
GROUP_NSAMPLE   = 8


def square_distance(new_xyz, xyz):
    """Return squared distances between every anchor and input point."""
    new_xyz_sq  = tf.reduce_sum(tf.square(new_xyz), axis=-1, keepdims=True)
    xyz_sq      = tf.reduce_sum(tf.square(xyz), axis=-1, keepdims=True)
    xyz_sq      = tf.transpose(xyz_sq, [0, 2, 1])
    cross       = tf.matmul(new_xyz, xyz, transpose_b=True)
    return tf.maximum(new_xyz_sq + xyz_sq - 2.0 * cross, 0.0)


def tflm_gather_batch_1(params, indices):
    """params [M, N], indices [M, K] -> [M, K]."""
    m               = tf.shape(params)[0]
    n               = tf.shape(params)[1]
    k               = tf.shape(indices)[1]
    row_offsets     = tf.reshape(tf.range(m, dtype=indices.dtype) * n, [m, 1])
    row_offsets     = tf.tile(row_offsets, [1, k])
    params_flat     = tf.reshape(params, [-1])
    flat_indices    = indices + row_offsets
    return tf.gather(params_flat, flat_indices)


def point_ball_set_topk(nsample, xyz, new_xyz, batch_frames):
    """Select the nearest input points for every anchor in each frame."""
    group_idx       = tf.tile(
        tf.reshape(tf.range(NUM_POINTS, dtype=tf.int32), [1, 1, NUM_POINTS]),
        [batch_frames, NUM_ANCHORS, 1],
    )
    sqrdists        = square_distance(new_xyz, xyz)
    _, sort_idx     = tf.math.top_k(-sqrdists, k=nsample)
    group_idx_flat  = tf.reshape(group_idx, [batch_frames * NUM_ANCHORS, NUM_POINTS])
    sort_idx_flat   = tf.reshape(sort_idx, [batch_frames * NUM_ANCHORS, nsample])
    grouped_flat    = tflm_gather_batch_1(group_idx_flat, sort_idx_flat)
    return tf.reshape(grouped_flat, [batch_frames, NUM_ANCHORS, nsample])


def gather_points_batch(points, idx, batch_frames):
    """Gather each frame's point features using its anchor-neighbor indices."""
    batch_idx   = tf.tile(
        tf.reshape(tf.range(batch_frames, dtype=idx.dtype), [batch_frames, 1, 1]),
        [1, NUM_ANCHORS, GROUP_NSAMPLE],
    )
    gather_idx  = tf.stack([batch_idx, idx], axis=-1)
    return tf.gather_nd(points, gather_idx)
