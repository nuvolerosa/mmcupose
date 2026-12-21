"""Training settings for the input-sizing study models.

Architecture flags and layers are defined in the model classes and cases.py.
Input dimensions and preprocessing come from the selected dataset pipeline.
"""

train_root      = '/input_sizing_study/logs/mmcupose/'

# Hyperparameters: _set_A only
hyperp_train_cfg_a  = dict(
    batch_size      = 32,
    lr              = 0.001,
    weight_decay    = 0.,
    loss_function   = "mae",
)

# Training schedule: MARS only
train_cfg_mars = dict(
    max_epochs  = 300,
    ckpt_freq   = 2,
    chunck_size = 30,
    train_id    = 'mars_e300_'
)
