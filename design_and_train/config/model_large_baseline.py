from config.data_pipeline_f32p64_mars import keypoints_involved, num_frames, backup_frames, point_cloud_size

train_root  = "/design_and_train/logs/baselines/large_baseline/"
model_id    = "large_baseline"

# info for building the model
model_config    = dict(
    type                = "MmMeshPredictor",
    point_cloud_size    = point_cloud_size,
    frame_len           = num_frames,
    criterion           = "mae",
    base_pointnet_cfg = dict(
        type        = "BasePointNet",
        channels    = [6, 8, 16, 24],
        kernel_size = 1
    ),
    global_module_cfg = dict(
        type = "GlobalModule",
        global_pointnet_cfg = dict(
            channels    = [24 + 4, 32, 48, 64],
            kernel_size = 1
        ),
        global_rnn_cfg = dict(
            in_channel              = 64,
            hidden_size             = 64,
            num_layers              = 3,
            batch_first             = True,
            dropout                 = 0.1,
            fc_channels             = [64, 16, 2],
            learnable_init_state    = False,
        )
    ),
    anchor_module_cfg=dict(
        type="AnchorModule",
        anchor_cfg=dict(
            grouping_nsample    = 8,
            xyz_range           = [-0.3, -0.3, -0.9, 0.3, 0.3, 1.5],
            xyz_interval        = [0.3, 0.3, 0.3]
        ),
        anchor_pointnet_cfg     = dict(
            channels            = [24+4+3, 32, 48, 64],
            kernel_size         = 1
        ),
        anchor_voxelnet_cfg=dict(
            channels            = [64, 96, 128, 64],
            kernel_sizes        = [(3,3,3), (5,1,1), (3,1,1)],
        ),
        anchor_rnn_cfg=dict(
            input_size              = 64,
            hidden_size             = 64,
            num_layers              = 3,
            batch_first             = True,
            dropout                 = 0.1,
            learnable_init_state    = False,
        )
    ),
    fusion_module_cfg=dict(
        type="SimpleKpFusionHead",
        channels=[128, 128, len(keypoints_involved)*3],
    ),
    train_cfg=dict(
        warmup_frames=0,
    ),
    test_cfg=dict(
        serial=False,
    )
)

# training configuration
hyperp_train_cfg_a  = dict(
    batch_size      = 32,
    lr              = 0.001, 
    weight_decay    = 0.,
    loss_function   = "mae", 
)

hyperp_train_cfg_b  = dict(
    batch_size      = 128,
    lr              = 0.0005, 
    weight_decay    = 0.01, 
    loss_function   = "mse", 
)

# training epochs split
train_cfg_mars      = dict(
        max_epochs  = 300,
        ckpt_freq   = 10,
        chunck_size = 50,
        train_id    = 'mars_e300_'
)
train_cfg_mmfi      = dict(
    max_epochs  = 104,
    ckpt_freq   = 4,
    chunck_size = 4, 
    train_id    = "mmfi_e100_" 
)
train_cfg_mri       = dict(
        max_epochs  = 120,
        ckpt_freq   = 5,
        chunck_size = 5,
    train_id    = "mri_e120_" 
)
train_cfg_mmcupose  = dict(
        max_epochs  = 300,
        ckpt_freq   = 1,
        chunck_size = 5,
        train_id    = "mmcupose_e300_",
)
