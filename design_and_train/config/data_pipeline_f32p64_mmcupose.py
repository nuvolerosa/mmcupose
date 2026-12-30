# mmcupose: subjects 1–4 supply training, validation, and seen evaluation.
# PCD: mmwave/pointcloud/default/{ep}.h5 (7 cols; load first 5 → xyz + Doppler + SNR).
# Split (same strategy as full set): per participant ordinal eps 1–18 train, 19–24 val, 25–30 test.
# Full 7-subject pickles backed up under data/mmcupose/splits_7subj_backup/.
# Aside subjects (subject 5, subject 6, subject 7): data/mmcupose/splits_3subj_aside/.
# tran_xyz = -mean skeleton centroid on info_train.pkl (all joints, all frames).
# NormalizePointAttr stats from train-set Doppler/SNR (pcd cols 3/4 with load_pcd_dim=5).
data_root   = "/externals/mwpose3d/data/mmcupose"
train_info  = 'info_train.pkl'
test_info   = 'info_test.pkl'         # full held-out evaluation set: seen + unseen
seen_info   = 'info_seen.pkl'         # held-out episodes of training subjects
val_info    = 'info_val.pkl'
unseen_info = 'info_unseen.pkl'       # subjects absent from training (5, 6, 7)


data_prefix = dict(
    pcd='mmwave',
    skel='skeleton'
)

# dataset specifications
keypoints_involved  = [i for i in range(0, 21) if i not in [7, 11]]
num_frames          = 32
backup_frames       = 5
point_cloud_size    = 64

# mean skeleton centroid (4-subj train): (0.04, 2.29, -0.57) → shift by negative
tran_xyz    = (-0.04, -2.29, 0.57)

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
        tran_xyz            = tran_xyz,
    ),
    dict(
        type                = 'PointCloudCoordinateTransform',
        tran_xyz            = tran_xyz,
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
        means               = (0.00314, 21.62121),
        stds                = (0.64582, 4.95810),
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
        tran_xyz            = tran_xyz,
    ),
    dict(
        type                = 'PointCloudCoordinateTransform',
        tran_xyz            = tran_xyz,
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
        means               = (0.00314, 21.62121),
        stds                = (0.64582, 4.95810),
    ),
    dict(
        type                = 'AddRangeDimension',
        insert_idx          = 3,
    ),
]
