data_root   = "/externals/mwpose3d/data/mri/"
train_info  = 'info_train.pkl'
test_info   = 'info_test.pkl'
val_info    = 'info_val.pkl'

filtered    = True
if filtered:
    suffix  = '_filtered'
else:
    suffix  = ''

data_prefix = dict(
    pcd='mmwave',
    skel='skeleton'
)

# dataset specifications
keypoints_involved  = [i for i in range(0, 17) if i not in [1,2,3,4]]
num_frames          = 32
backup_frames       = 5
point_cloud_size    = 64

# parameters for data pre-processing
train_pipeline  = [
    dict(
        type                = 'LoadMultiFrameFromH5',
        load_pcd_dim        = 5,
        num_frames          = num_frames,
        backup_frames       = backup_frames,
        empty_frame_op      = 'prev'
    ),
    dict(
        type                = 'RandomFrameDrop',
        drop_prob           = 0.05,
        max_drop            = 5,
    ),
    dict(
        type                = 'SequenceClip',
        mode                = 'last',
        sequence_length     = num_frames
    ),
    dict(
        type                = 'SkeletonKeypointFilter',
        keypoints_involved  = keypoints_involved,
    ),
    dict(
        type                = 'SkeletonCoordinateTransform',
        tran_xyz            = (0, -2.38, 0)
    ),
    dict(
        type                = 'PointCloudCoordinateTransform',
        tran_xyz            = (0, -2.38, 0),
    ),
    dict(
        type                = 'RandomTransform',
        transform_prob      = 0.8,
        sigma_xyz           = (0.02, 0.02, 0.02),
        max_d_xyz           = (0.1, 0.1, 0.1)
    ),
    dict(
        type                = 'PointDuplicator',
        target_num_points   = point_cloud_size,
    ),
    dict(
        type                = 'PointSortAndClip',
        target_num_points   = point_cloud_size,
        sort_dim            = 4,
        sort_order          = 'desc'
    ),
    dict(
        type                = 'NormalizePointAttr',
        attr_indices        = (3, 4,),
        means               = (0.0, 28.98583),
        stds                = (0.45029, 35.79703)
    ),
    dict(
        type                = 'AddRangeDimension',
        insert_idx          = 3,
    ),
]

test_pipeline   = [
    dict(
        type                = 'LoadMultiFrameFromH5',
        load_pcd_dim        = 5,
        num_frames          = num_frames,
        backup_frames       = backup_frames,
        empty_frame_op      = 'prev'
    ),
    dict(
        type                = 'SequenceClip',
        mode                = 'last',
        sequence_length     = num_frames
    ),
    dict(
        type                = 'SkeletonKeypointFilter',
        keypoints_involved  = keypoints_involved,
    ),
    dict(
        type                = 'SkeletonCoordinateTransform',
        tran_xyz            = (0, -2.38, 0)
    ),
    dict(
        type                = 'PointCloudCoordinateTransform',
        tran_xyz            = (0, -2.38, 0),
    ),
    dict(
        type                = 'PointDuplicator',
        target_num_points   = point_cloud_size,
    ),
    dict(
        type                = 'PointSortAndClip',
        target_num_points   = point_cloud_size,
        sort_dim            = 4,
        sort_order          = 'desc'
    ),
    dict(
        type                = 'NormalizePointAttr',
        attr_indices        = (3, 4,),
        means               = (0.0, 28.98583),
        stds                = (0.45029, 35.79703)
    ),
    dict(
        type                = 'AddRangeDimension',
        insert_idx          = 3,
    ),
]