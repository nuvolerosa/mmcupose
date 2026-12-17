# set the right path to design_and_train
import os
import sys
ROOT    = os.path.abspath(os.path.join(os.path.dirname(__file__), "../"))
sys.path.insert(0, ROOT)
# import libraris
import time
import argparse
import tensorflow as tf
# import depenencies
from dataset.dataset_generator import TfDatasetGenerator
from dataset.index_shuffle import make_index_shuffled_dataset
from config.resolve import build_baseline_model, load_baseline_config
from utils.checkpoints import restore_checkpoints, save_training_checkpoint
from utils.training import make_train_step, set_global_seed, DEFAULT_SEED
from utils.progress import TrainingProgress

# parse arguments ===========================================================================================================================
parser  = argparse.ArgumentParser()
parser.add_argument("--baseline", required=True)
parser.add_argument("--dataset", required=True)
parser.add_argument("--hpid", default="_set_A")
parser.add_argument("--seed", type=int, default=DEFAULT_SEED)
args    = parser.parse_args()

baseline    = str(args.baseline)
dataset     = str(args.dataset)
hpid        = str(args.hpid)
seed        = int(args.seed)
set_global_seed(seed)

# load training configurations =============================================================================================================
cfg         = load_baseline_config(baseline, dataset, hpid, split="train")
train_cfg   = cfg.train_cfg
hp_cfg      = cfg.hyperp_train_cfg

# define paths ==============================================================================================================================
work_dir    = os.getcwd()

data_root   = work_dir + cfg.data_root
train_root  = work_dir + cfg.train_root + dataset + '/' + hpid + '/'

checkpoints_path    = train_root+'/checkpoints/'
saved_model_path    = train_root+'/saved_model/'
log_file            = train_root+'/training_history.txt'

os.makedirs(os.path.dirname(log_file), exist_ok=True)
os.makedirs(checkpoints_path, exist_ok=True)
os.makedirs(os.path.dirname(saved_model_path), exist_ok=True)

progress    = TrainingProgress(
    model=baseline, dataset=dataset, hpid=hpid,
    num_frames=cfg.num_frames, point_cloud_size=cfg.point_cloud_size,
    hyperparameters=hp_cfg, seed=seed, log_file=log_file,
)

# build dataset ==============================================================================================================================
motion_dataset      = TfDatasetGenerator(cfg.data_info, data_root, cfg.data_prefix, cfg.pipeline)
output_signature    = motion_dataset.output_signature()
progress.dataset_ready(len(motion_dataset))
tf_dataset      = tf.data.Dataset.from_generator(motion_dataset.gen, output_signature=output_signature)
tf_dataset_save = tf_dataset.batch(1)

# build the model ==============================================================================================================================
optimizer       = tf.keras.optimizers.AdamW(learning_rate = hp_cfg['lr'], weight_decay = hp_cfg['weight_decay'])
baseline_model  = build_baseline_model(baseline, cfg, optimizer=optimizer)

# restore/create checkpoints
progress.message(f"Restoring training state: {checkpoints_path}")
ckpt_state  = restore_checkpoints(baseline_model,
                                optimizer,
                                checkpoints_path,
                                log_file=log_file,)
epoch_ckpt  = ckpt_state.epoch_ckpt
ckpt        = ckpt_state.checkpoint
progress.resumed(ckpt_state.initial_epoch, train_cfg)

# training ==============================================================================================================================================
if baseline == "large_baseline":
    if ckpt_state.initial_epoch >= train_cfg["max_epochs"]:
        print(f"--- Training: skipped (already reached max_epochs={train_cfg['max_epochs']})")
    else:
        t_toti      = time.time()
        train_step  = make_train_step()
        chunk_step  = 0
        for epoch in range(ckpt_state.initial_epoch, train_cfg['max_epochs']):
            chunk_step  = chunk_step + 1
            t_i         = time.time()
            progress.epoch_started(epoch)
            tf_dataset_train    = make_index_shuffled_dataset(
                motion_dataset, output_signature, hp_cfg["batch_size"], seed, epoch
            )
            for batch in tf_dataset_train:
                loss    = train_step(batch, baseline_model, optimizer)
            t_f         = time.time()
            log_line    = f"Epoch {epoch} || Time : {t_f - t_i:4g} sec || Loss: {loss:5g} cm2"
            with open(log_file, "a") as f:
                f.write(log_line + "\n")
            progress.epoch_completed(t_f - t_i, loss)
            epoch_ckpt.assign(epoch + 1)
            if (epoch_ckpt.numpy() % train_cfg['ckpt_freq'] == 0) or (epoch_ckpt.numpy() == train_cfg['max_epochs']):
                progress.message(f"Saving checkpoint at epoch {int(epoch_ckpt.numpy())}: {checkpoints_path}")
                save_training_checkpoint(ckpt, checkpoints_path, int(epoch_ckpt.numpy()))
                progress.message("Checkpoint saved.")
                for batch in tf_dataset_save.take(1):
                        _   = baseline_model(batch["input"])
                progress.message(f"Saving SavedModel: {saved_model_path}")
                baseline_model.save(saved_model_path)
                progress.message("SavedModel saved.")
            if chunk_step == train_cfg['chunck_size']:
                break
        t_totf  = time.time()
# save the trained model
for batch in tf_dataset_save.take(1):
    _   = baseline_model(batch["input"])
progress.message(f"Saving SavedModel: {saved_model_path}")
baseline_model.save(saved_model_path)
progress.message("SavedModel saved.")
progress.finished(int(epoch_ckpt.numpy()))
