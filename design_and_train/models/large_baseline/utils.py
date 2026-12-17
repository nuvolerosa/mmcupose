import tensorflow as tf

def square_distance(new_xyz, xyz):
    """
    new_xyz: [B, M, C]
    xyz: [B, N, C]
    return: [B, M, N] squared distances
    """
    # sum of squares
    new_xyz_sq  = tf.reduce_sum(tf.square(new_xyz), axis=-1, keepdims=True)   
    xyz_sq      = tf.reduce_sum(tf.square(xyz), axis=-1, keepdims=True)       
    xyz_sq      = tf.transpose(xyz_sq, [0, 2, 1])                             

    # cross term
    cross   = tf.matmul(new_xyz, xyz, transpose_b=True)                         

    # squared distances
    sqrdists    = new_xyz_sq + xyz_sq - 2 * cross
    sqrdists    = tf.maximum(sqrdists, 0.0)  # avoid negative due to numerical errors
    return sqrdists


def point_ball_set(nsample, xyz, new_xyz):
    """
    Input:
        nsample: number of points to sample
        xyz: all points, [B, N, 3]
        new_xyz: anchor points [B, S, 3]
    Return:
        group_idx: grouped points index, [B, S, nsample]
    """
    B   = tf.shape(xyz)[0]
    N   = tf.shape(xyz)[1]
    S   = tf.shape(new_xyz)[1]

    # 1. Create a "group index" tensor [B, S, N]
    group_idx   = tf.reshape(tf.range(N, dtype=tf.int32), [1, 1, N])
    group_idx   = tf.tile(group_idx, [B, S, 1])

    # 2. Compute squared distances [B, S, N]
    sqrdists    = square_distance(new_xyz, xyz)

    # 3. Get the nsample closest points
    sort_idx    = tf.argsort(sqrdists, axis=-1, direction='ASCENDING')  
    sort_idx    = sort_idx[:, :, :nsample]                               

    # 4. Gather indices using flattened batch
    group_idx_flat  = tf.reshape(group_idx, [B * S, N])                
    sort_idx_flat   = tf.reshape(sort_idx, [B * S, nsample])            

    grouped_flat    = tf.gather(group_idx_flat, sort_idx_flat, batch_dims=1)  
    group_idx_out   = tf.reshape(grouped_flat, [B, S, nsample])              

    return group_idx_out

def index_points(points, idx):
    """
    Args:
        points: [B, N, C]
        idx:    [B, S] or [B, S, K]
    Returns:
        new_points: [B, S, C] or [B, S, K, C]
    """
    idx_shape   = tf.shape(idx)
    B           = idx_shape[0]
    rank        = tf.rank(idx)

    # Create batch indices of same shape as idx
    batch_range     = tf.range(B, dtype=idx.dtype)  
    view_shape      = tf.concat([[B], tf.ones([rank - 1], dtype=tf.int32)], axis=0)
    batch_idx       = tf.reshape(batch_range, view_shape)  
    repeat_shape    = tf.concat([[1], idx_shape[1:]], axis=0)
    batch_idx       = tf.tile(batch_idx, repeat_shape)     

    # Merge indices → shape [B, S, ..., 2]
    gather_idx  = tf.stack([batch_idx, idx], axis=-1)
    
    # Use gather_nd (TensorFlow’s equivalent of PyTorch advanced indexing)
    return tf.gather_nd(points, gather_idx)