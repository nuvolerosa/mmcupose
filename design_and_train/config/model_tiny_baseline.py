train_root  = '/design_and_train/logs/baselines/tiny_baseline/'
model_id    = "tiny_baseline"

# info for building the model
model_config    = dict(
    cnn_cfg = dict(
        type                    = "Spatial-FE",
        channels                = [16, 24, 16], #[16,32,16],
        groups                  = 1,
        drop_rate               = 0.1,
        kernel_regularizer      = 0.0,
        activity_regularizer    = 0.0
    ),
    tcn_cfg = dict(
        type                    = "Temporal-FE",
        channels                = 16, #24
        groups                  = 1,
        drop_rate               = 0.1,
        kernel_regularizer      = 0.0,
        activity_regularizer    = 0.0
    ),
    reg_cfg = dict(
        type                    = "Regression-Head",
        units                   = [32, 32],
        drop_rate               = 0.1,
        kernel_regularizer      = 0.0,
        activity_regularizer    = 0.0
    ),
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
train_cfg_mars          = dict(
        max_epochs  = 300,
        ckpt_freq   = 10,
        chunck_size = 50,
        train_id    = 'mars_e300_'
)
train_cfg_mmfi          = dict(
    max_epochs  = 104,
    ckpt_freq   = 4,
    chunck_size = 4, 
    train_id    = "mmfi_e100_" 
)
train_cfg_mri           = dict(
        max_epochs  = 120,
        ckpt_freq   = 5,
        chunck_size = 5,
    train_id    = "mri_e120_" 
)
train_cfg_mmcupose      = dict(
        max_epochs  = 300,
        ckpt_freq   = 1,
        chunck_size = 5,
        train_id    = "mmcupose_e300_",
)
train_cfg_signifydemo   = dict(
        max_epochs  = 300,
        ckpt_freq   = 1,
        chunck_size = 5,
        train_id    = "signifydemo_e300_",
)
train_cfg_walking       = dict(
        max_epochs  = 300,
        ckpt_freq   = 1,
        chunck_size = 5,
        train_id    = "walking_e300_",
)
