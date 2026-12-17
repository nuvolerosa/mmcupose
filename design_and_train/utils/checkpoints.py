import os
import re
from dataclasses import dataclass

import tensorflow as tf


def latest_weights_checkpoint_epoch(save_dir: str):
    """Find the highest-epoch legacy weights file in a checkpoint directory."""
    latest_path     = None
    latest_epoch    = 0
    pattern         = re.compile(r"^ckpt_e(\d+)\.weights\.h5$")
    if not os.path.isdir(save_dir):
        return latest_path, latest_epoch
    for name in os.listdir(save_dir):
        match   = pattern.match(name)
        if not match:
            continue
        epoch_id    = int(match.group(1))
        if epoch_id > latest_epoch:
            latest_epoch    = epoch_id
            latest_path     = os.path.join(save_dir, name)
    return latest_path, latest_epoch


@dataclass
class TrainingCheckpointState:
    """Restored model/optimizer checkpoint and completed-epoch counter."""
    initial_epoch: int
    epoch_ckpt: tf.Variable
    checkpoint: tf.train.Checkpoint


def create_training_checkpoint(model, optimizer) -> tuple[tf.Variable, tf.train.Checkpoint]:
    """Track model, optimizer, and epoch using the existing checkpoint schema."""
    epoch_ckpt  = tf.Variable(0, dtype=tf.int64)
    checkpoint  = tf.train.Checkpoint(
        model       =model,
        optimizer   =optimizer,
        epoch       =epoch_ckpt,
    )
    return epoch_ckpt, checkpoint


def _prepare_optimizer_slots(optimizer, model) -> None:
    """Create optimizer state variables before strict checkpoint restoration."""
    if hasattr(optimizer, "build"):
        optimizer.build(model.trainable_variables)
        return
    zeros   = [tf.zeros_like(v) for v in model.trainable_variables]
    optimizer.apply_gradients(zip(zeros, model.trainable_variables))


def find_latest_checkpoint_prefix(checkpoints_path: str) -> str | None:
    """Return latest TF checkpoint prefix, including legacy nested layouts."""
    if not os.path.isdir(checkpoints_path):
        return None

    latest  = tf.train.latest_checkpoint(checkpoints_path)
    if latest is not None:
        return latest

    nested_latest   = []
    for name in os.listdir(checkpoints_path):
        sub = os.path.join(checkpoints_path, name)
        if not os.path.isdir(sub):
            continue
        nested  = tf.train.latest_checkpoint(sub)
        if nested is not None:
            nested_latest.append(nested)

    if not nested_latest:
        return None

    def _epoch_from_prefix(prefix: str) -> int:
        match   = re.search(r"ckpt_e(\d+)", os.path.basename(prefix))
        return int(match.group(1)) if match else -1

    return max(nested_latest, key=_epoch_from_prefix)


def save_training_checkpoint(
    checkpoint: tf.train.Checkpoint,
    checkpoints_path: str,
    epoch_id: int,
) -> None:
    """Save all training state under the existing ckpt_e{epoch} prefix."""
    checkpoint.save(os.path.join(checkpoints_path, f"ckpt_e{epoch_id}"))


def _restore_tf_checkpoint(model, optimizer, checkpoints_path: str) -> TrainingCheckpointState:
    epoch_ckpt, checkpoint  = create_training_checkpoint(model, optimizer)

    latest  = find_latest_checkpoint_prefix(checkpoints_path)
    if latest:
        _prepare_optimizer_slots(optimizer, model)
        status  = checkpoint.restore(latest)
        status.assert_existing_objects_matched()
        status.assert_consumed()
        if int(epoch_ckpt.numpy()) == 0:
            match   = re.search(r"ckpt_e(\d+)", os.path.basename(latest))
            if match:
                epoch_ckpt.assign(int(match.group(1)))
        print(f"Checkpoint fully restored from: {latest}")
    else:
        latest_weights, initial_epoch   = latest_weights_checkpoint_epoch(checkpoints_path)
        if latest_weights is not None:
            _prepare_optimizer_slots(optimizer, model)
            model.load_weights(latest_weights)
            epoch_ckpt.assign(initial_epoch)
            print(
                f"Restored legacy weights-only checkpoint from {latest_weights} "
                f"(epoch {initial_epoch}); optimizer state re-initialized"
            )

    return TrainingCheckpointState(
        initial_epoch=int(epoch_ckpt.numpy()),
        epoch_ckpt=epoch_ckpt,
        checkpoint=checkpoint,
    )


def _setup_training_checkpoint(
    model,
    optimizer,
    checkpoints_path: str,
    *,
    log_file: str | None = None,
) -> TrainingCheckpointState:
    os.makedirs(checkpoints_path, exist_ok=True)
    if log_file is not None:
        os.makedirs(os.path.dirname(log_file), exist_ok=True)
        from design_and_train.utils.training import init_training_log

        init_training_log(log_file)

    return _restore_tf_checkpoint(model, optimizer, checkpoints_path)


def restore_checkpoints(
    model,
    optimizer,
    checkpoints_path: str,
    *,
    log_file: str | None = None,
) -> TrainingCheckpointState:
    """Restore (or create) a TF training checkpoint for any model type."""
    return _setup_training_checkpoint(
        model,
        optimizer,
        checkpoints_path,
        log_file=log_file,
    )
