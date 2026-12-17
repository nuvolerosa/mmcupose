"""Training settings for the mmcupose models.

Architecture flags and layers are defined in the model classes and cases.py.
Input dimensions and preprocessing come from the selected dataset pipeline.
"""

train_root  = '/design_and_train/logs/mmcupose/'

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
        chunck_size = 10,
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
        chunck_size = 50,
        train_id    = "mmcupose_e300_",
)
train_cfg_signifydemo   = dict(
        max_epochs  = 300,
        ckpt_freq   = 1,
        chunck_size = 50,
        train_id    = "signifydemo_e300_",
)
train_cfg_walking       = dict(
        max_epochs  = 300,
        ckpt_freq   = 1,
        chunck_size = 50,
        train_id    = "walking_e300_",
)
train_cfg_radar3drehab  = dict(
        max_epochs  = 300,
        ckpt_freq   = 10,
        chunck_size = 10,
        train_id    = "radar3drehab_e300_",
)
