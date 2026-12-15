"""Shuffle window indices before preprocessing, without buffering all samples."""

import numpy as np
import tensorflow as tf


def make_index_shuffled_dataset(motion_dataset, output_signature, batch_size, seed, epoch):
    """Return one epoch; absolute epoch preserves sample order across resumes.

    This RNG is separate from NumPy's global RNG used by data augmentation.
    Inputs and targets are loaded together by tf_getitem for each window.
    """

    # Derive the index order from the seed and absolute epoch using a local RNG.
    indices = np.random.default_rng(np.random.SeedSequence([int(seed), int(epoch)])).permutation(len(motion_dataset))

    # Load each input and target together in the selected order.
    def generate():
        """Load paired windows in the precomputed index order."""
        for index in indices:
            sample = motion_dataset.tf_getitem(int(index))
            yield { "input": sample["pcd_frames"].astype("float32"),
                    "target": sample["skel_frames"].astype("float32"),
                    }

    # Batch and prefetch the samples for this epoch.
    return (tf.data.Dataset.from_generator(generate, output_signature=output_signature)
            .batch(batch_size)
            .prefetch(tf.data.AUTOTUNE)
        )
