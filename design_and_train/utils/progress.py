"""Console-only progress messages shared by the training runners."""

import time


class TrainingProgress:
    """Report training stages without changing history files or training state."""

    def __init__(self, *, model, dataset, hpid, num_frames, point_cloud_size,
                 hyperparameters, seed, log_file):
        self.batch_size = hyperparameters["batch_size"]
        self.loss_name  = hyperparameters["loss_function"].upper()
        self.message(f"\nTraining {model} | {dataset} | {hpid}")
        self.message(
            f"Input: {num_frames} frames x {point_cloud_size} points | "
            f"batch size: {self.batch_size} | seed: {seed}"
        )
        self.message(
            f"AdamW | learning rate: {hyperparameters['lr']:g} | "
            f"weight decay: {hyperparameters['weight_decay']:g} | loss: {self.loss_name}"
        )
        self.message(f"History: {log_file}")
        self.message("Loading training data...")

    @staticmethod
    def message(text):
        """Print immediately, including when stdout is redirected."""
        print(text, flush=True)

    def dataset_ready(self, windows):
        """Report the dataset size and expected batch count."""
        self.total_batches  = (windows + self.batch_size - 1) // self.batch_size
        self.message(
            f"Training windows: {windows} | batches per epoch: {self.total_batches} | "
            "shuffle: indices"
        )
        self.message("Building model...")

    def resumed(self, initial_epoch, train_cfg):
        """Describe the restored epoch and the work planned for this invocation."""
        self.initial_epoch      = initial_epoch
        self.max_epochs         = train_cfg["max_epochs"]
        self.end_epoch          = min(initial_epoch + train_cfg["chunck_size"], self.max_epochs)
        self.invocation_start   = time.monotonic()
        if initial_epoch >= self.max_epochs:
            self.message(f"Training already complete: {initial_epoch}/{self.max_epochs} epochs.")
        else:
            state   = "Starting fresh" if initial_epoch == 0 else f"Resumed at {initial_epoch}/{self.max_epochs} epochs"
            self.message(
                f"{state}; this invocation runs epochs {initial_epoch + 1}-{self.end_epoch}."
            )

    def epoch_started(self, epoch):
        """Announce one absolute, zero-based epoch."""
        self.epoch  = epoch + 1
        self.message(f"Epoch {self.epoch}/{self.max_epochs} started")


    def epoch_completed(self, elapsed, loss):
        """Label the runner's existing loss as a last-batch value."""
        self.message(
            f"Epoch {self.epoch}/{self.max_epochs} finished | {elapsed:.1f} s | "
            f"last-batch {self.loss_name}: {loss:.6g}"
        )

    def finished(self, completed_epoch):
        """Report the completed work after the final model export."""
        elapsed     = time.monotonic() - self.invocation_start
        completed   = completed_epoch - self.initial_epoch
        unit        = "epoch" if completed == 1 else "epochs"
        self.message(
            f"Invocation finished: {completed} {unit} | "
            f"total {completed_epoch}/{self.max_epochs} | {elapsed / 60:.1f} min\n"
        )
