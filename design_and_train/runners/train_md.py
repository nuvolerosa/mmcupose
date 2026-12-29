# LLC = Large Layer Compression

# set the right path to design_and_train
import os
import sys
ROOT    = os.path.abspath(os.path.join(os.path.dirname(__file__), "../"))
REPO_ROOT   = os.path.dirname(ROOT)
sys.path.insert(0, REPO_ROOT)
sys.path.insert(0, ROOT)
# import libraris
import time
import argparse
import tensorflow as tf
# import configurations
from config.resolve import load_md_config
# import depenencies
from dataset.dataset_generator import TfDatasetGenerator
from dataset.index_shuffle import make_index_shuffled_dataset
from utils.training import make_train_step, set_global_seed, DEFAULT_SEED
from utils.progress import TrainingProgress
from utils.checkpoints import restore_checkpoints, save_training_checkpoint
from models.model_design.cases import cases
# Parse argument ===============================================================================================================================
parser  = argparse.ArgumentParser()
parser.add_argument('--tb', required=True, choices=["lstm", "tcn", "srnn"], help="Temporal backbone")
parser.add_argument('--case', required=True, help="Case identifier passed from the bash script")
parser.add_argument("--dataset", default="mars")
parser.add_argument("--hpid", default="_set_A")
parser.add_argument("--seed", default=DEFAULT_SEED, help="RNG seed for reproducibility")

args    = parser.parse_args()
tb      = str(args.tb)
case    = str(args.case) 
dataset = str(args.dataset)
hpid    = str(args.hpid)
seed    = int(args.seed)
set_global_seed(seed)

# train/hp config =======================================================================================================================================
cfg         = load_md_config(dataset, hpid, split="train")
train_cfg   = cfg.train_cfg
hp_cfg      = cfg.hyperp_train_cfg

# Write file names ==============================================================================================================================
work_dir    = REPO_ROOT

data_root   = work_dir + cfg.data_root
train_root  = work_dir + cfg.train_root + case + '/' + tb + '/' + dataset + '/' + hpid

checkpoints_path    = train_root+'/checkpoints/'
saved_model_path    = train_root+'/saved_model/'
log_file            = train_root+'/training_history.txt'

os.makedirs(os.path.dirname(log_file), exist_ok=True)
os.makedirs(checkpoints_path, exist_ok=True)
os.makedirs(os.path.dirname(saved_model_path), exist_ok=True)

progress    = TrainingProgress(
    model=f"{case}/{tb}", dataset=dataset, hpid=hpid,
    num_frames=cfg.num_frames, point_cloud_size=cfg.point_cloud_size,
    hyperparameters=hp_cfg, seed=seed, log_file=log_file,
)

# Build the dataset ==============================================================================================================================
motion_dataset      = TfDatasetGenerator(cfg.data_info, data_root, cfg.data_prefix, cfg.pipeline)
output_signature    = motion_dataset.output_signature()
progress.dataset_ready(len(motion_dataset))
tf_dataset      = tf.data.Dataset.from_generator(motion_dataset.gen, output_signature=output_signature)
tf_dataset_save = tf_dataset.batch(1)

# Build the models ==============================================================================================================================
optimizer   = tf.keras.optimizers.AdamW(  learning_rate   = hp_cfg['lr'], 
                                        weight_decay    = hp_cfg['weight_decay'])
njoint      = len(cfg.keypoints_involved)

ablation_case   = cases(case)
dummy_input     = tf.zeros((1, cfg.num_frames, cfg.point_cloud_size, 6))
if tb == 'lstm':
    from models.model_design.mmmesh_LSTM import MmMeshPredictorTF
    compressed_model    = MmMeshPredictorTF(_base   = ablation_case['base'],
                                    _global = ablation_case['global'],
                                    _anchor = ablation_case['anchor'],
                                    _fusion = ablation_case['fusion'],
                                    _att    = ablation_case['att'],
                                    _rnn    = ablation_case['rnn'],
                                    _njoint = njoint,
                                    _loss = hp_cfg["loss_function"])
    _                   = compressed_model(dummy_input)
elif tb == 'tcn':
    from models.model_design.mmmesh_TCN import MmMeshPredictorTF
    compressed_model    = MmMeshPredictorTF(_base   = ablation_case['base'],
                                    _global = ablation_case['global'],
                                    _anchor = ablation_case['anchor'],
                                    _fusion = ablation_case['fusion'],
                                    _att    = ablation_case['att'],
                                    _rnn    = ablation_case['rnn'],
                                    _njoint = njoint,
                                    _loss = hp_cfg["loss_function"])
    _                   = compressed_model(dummy_input)
elif tb == 'srnn':
    from models.model_design.mmmesh_SRNN import MmMeshPredictorTF
    compressed_model    = MmMeshPredictorTF(_base   = ablation_case['base'],
                                    _global = ablation_case['global'],
                                    _anchor = ablation_case['anchor'],
                                    _fusion = ablation_case['fusion'],
                                    _att    = ablation_case['att'],
                                    _rnn    = ablation_case['rnn'],
                                    _njoint = njoint,
                                    _loss = hp_cfg["loss_function"])
    _                   = compressed_model(dummy_input)
compressed_model.summary()

# Restore or create checkpoints ======================================================================================================
progress.message(f"Restoring training state: {checkpoints_path}")
ckpt_state  = restore_checkpoints(
                compressed_model,
                optimizer,
                checkpoints_path,
                log_file=log_file,
                )
epoch_ckpt  = ckpt_state.epoch_ckpt
ckpt        = ckpt_state.checkpoint
progress.resumed(ckpt_state.initial_epoch, train_cfg)

# Train the models ===================================================================================================================
t_toti      = time.time()
train_step  = make_train_step()
chunk_step  = 0
for epoch in range(ckpt_state.initial_epoch, train_cfg['max_epochs']):
    chunk_step  = chunk_step + 1
    t_i         = time.time()
    progress.epoch_started(epoch)
    tf_dataset_train    = make_index_shuffled_dataset(motion_dataset, output_signature, hp_cfg["batch_size"], seed, epoch)
    for batch in tf_dataset_train:
        loss    = train_step(batch, compressed_model, optimizer)
    t_f         = time.time()
    log_line    = f"Epoch {epoch} || Time : {t_f - t_i:4g} sec || Loss: {loss:5g} cm2"
    with open(log_file, "a") as f:
        f.write(log_line + "\n")
    progress.epoch_completed(t_f - t_i, loss)
    epoch_ckpt.assign(epoch + 1)
    if (epoch_ckpt.numpy() % train_cfg['ckpt_freq'] == 0) or (epoch_ckpt.numpy() == train_cfg['max_epochs']-1):
        progress.message(f"Saving checkpoint at epoch {int(epoch_ckpt.numpy())}: {checkpoints_path}")
        save_training_checkpoint(ckpt, checkpoints_path, int(epoch_ckpt.numpy()))
        progress.message("Checkpoint saved.")
    if chunk_step == train_cfg['chunck_size']:
        break
t_totf  = time.time()
progress.message(f"Saving SavedModel: {saved_model_path}")
compressed_model.save(saved_model_path)
progress.message("SavedModel saved.")
progress.finished(int(epoch_ckpt.numpy()))
