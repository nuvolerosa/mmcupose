"""Train mmcupose GF-TCN with selected input features."""

# Set the path to design_and_train and the repository root.
import sys
from pathlib import Path

ROOT        = Path(__file__).resolve().parents[1]
REPO_ROOT   = ROOT.parent
sys.path.insert(0, str(REPO_ROOT))
sys.path.insert(0, str(ROOT))

# Import libraries.
import time
import argparse
import tensorflow as tf

# Import configurations and dependencies.
from config.resolve import load_mmcupose_config
from dataset.dataset_generator import TfDatasetGenerator
from dataset.index_shuffle import make_index_shuffled_dataset
from design_and_train.utils.training import (
    DEFAULT_SEED, make_train_step, select_features, set_global_seed,
)
from design_and_train.utils.progress import TrainingProgress
from design_and_train.utils.checkpoints import restore_checkpoints, save_training_checkpoint

# Enable GPU memory growth before building the model.
for gpu in tf.config.list_physical_devices("GPU"):
    tf.config.experimental.set_memory_growth(gpu, True)

# Parse arguments ======================================================================================================
parser = argparse.ArgumentParser(description=__doc__)
parser.add_argument("--tb", required=True)
parser.add_argument("--case", required=True)
parser.add_argument("--dataset", required=True)
parser.add_argument("--data_spec", required=True)
parser.add_argument("--channels", required=True)
parser.add_argument("--hpid", required=True)
parser.add_argument("--seed", type=int, default=DEFAULT_SEED)

args        = parser.parse_args()
tb          = args.tb
case        = args.case
dataset     = args.dataset
data_spec   = args.data_spec
channels    = args.channels
hpid        = args.hpid
seed        = args.seed
set_global_seed(seed)

if (case, tb) != ("GF_woa_1tb", "tcn"):
    parser.error("mmcupose supports only GF_woa_1tb/tcn")

# Load training and hyperparameter settings ============================================================================
cfg         = load_mmcupose_config(dataset, hpid, split="train", data_spec=data_spec)
train_cfg   = cfg.train_cfg
hp_cfg      = cfg.hyperp_train_cfg
feat_idxs   = tuple("xyzrdi".index(channel) for channel in channels)
in_channels = len(feat_idxs)
loss_name   = hp_cfg["loss_function"].upper()
loss_unit   = "m" if hp_cfg["loss_function"] == "mae" else "m2"

# Define paths =========================================================================================================
data_root   = REPO_ROOT / cfg.data_root.lstrip("/")
train_root  = REPO_ROOT / cfg.train_root.lstrip("/")

# Separate runs by input layout and features.
train_root          = train_root / case / tb / dataset / hpid / f"{data_spec}_{channels}"
checkpoints_path    = train_root / "checkpoints"
saved_model_path    = train_root / "saved_model"
log_file            = train_root / "training_history.txt"
checkpoints_path.mkdir(parents=True, exist_ok=True)

progress = TrainingProgress(
    model               = f"{case}/{tb} | {data_spec}_{channels}",
    dataset             = dataset,
    hpid                = hpid,
    num_frames          = cfg.num_frames,
    point_cloud_size    = cfg.point_cloud_size,
    hyperparameters     = hp_cfg,
    seed                = seed,
    log_file            = log_file,
)

# Build the dataset ====================================================================================================
motion_dataset      = TfDatasetGenerator(cfg.data_info, str(data_root), cfg.data_prefix, cfg.pipeline)
output_signature    = motion_dataset.output_signature()
progress.dataset_ready(len(motion_dataset))

# Build the model ======================================================================================================
optimizer   = tf.keras.optimizers.AdamW(learning_rate=hp_cfg["lr"], weight_decay=hp_cfg["weight_decay"])
njoint      = len(cfg.keypoints_involved)
dummy_input = tf.zeros((1, cfg.num_frames, cfg.point_cloud_size, in_channels))

from design_and_train.models.mmcupose.mmmesh_TCN import MmMeshPredictorTF

model = MmMeshPredictorTF(_njoint=njoint, _loss=hp_cfg["loss_function"])
model(dummy_input, training=False)
model.summary()

# Restore or create checkpoints ========================================================================================
progress.message(f"Restoring training state: {checkpoints_path}")
ckpt_state  = restore_checkpoints(model, optimizer, str(checkpoints_path), log_file=str(log_file))
epoch_ckpt  = ckpt_state.epoch_ckpt
ckpt        = ckpt_state.checkpoint
progress.resumed(ckpt_state.initial_epoch, train_cfg)

# Train the model ======================================================================================================
train_step  = make_train_step()
end_epoch   = min(ckpt_state.initial_epoch + train_cfg["chunck_size"], train_cfg["max_epochs"])
for epoch in range(ckpt_state.initial_epoch, end_epoch):
    progress.epoch_started(epoch)
    t_i                 = time.time()
    tf_dataset_train    = make_index_shuffled_dataset(
        motion_dataset, output_signature, hp_cfg["batch_size"], seed, epoch,
    )
    for batch in tf_dataset_train:
        batch   = select_features(batch, feat_idxs)
        loss    = train_step(batch, model, optimizer)
    elapsed     = time.time() - t_i
    log_line    = f"Epoch {epoch} || Time : {elapsed:4g} sec || Last-batch {loss_name}: {float(loss):5g} {loss_unit}"
    with log_file.open("a") as handle:
        handle.write(log_line + "\n")
    progress.epoch_completed(elapsed, float(loss))
    epoch_ckpt.assign(epoch + 1)
    if int(epoch_ckpt.numpy()) % train_cfg["ckpt_freq"] == 0 or int(epoch_ckpt.numpy()) == train_cfg["max_epochs"]:
        progress.message(f"Saving checkpoint at epoch {int(epoch_ckpt.numpy())}: {checkpoints_path}")
        save_training_checkpoint(ckpt, str(checkpoints_path), int(epoch_ckpt.numpy()))
        progress.message("Checkpoint saved.")

# Save the model =======================================================================================================
if ckpt_state.initial_epoch < train_cfg["max_epochs"] or not (saved_model_path / "saved_model.pb").is_file():
    progress.message(f"Saving SavedModel: {saved_model_path}")
    model.save(saved_model_path)
    progress.message("SavedModel saved.")
else:
    progress.message("Keeping existing SavedModel: training is already complete.")
progress.finished(int(epoch_ckpt.numpy()))
