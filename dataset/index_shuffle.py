"""Shuffle window indices before preprocessing, without buffering all samples."""

import numpy as np
import tensorflow as tf


def make_index_shuffled_dataset(motion_dataset, output_signature, batch_size, seed, epoch):
    """Return one epoch; absolute epoch preserves sample order across resumes.

    This RNG is separate from NumPy's global RNG used by data augmentation.
    Inputs and targets are loaded together by tf_getitem for each window.
    """

    # creates order, e.g. indices = [0, 5, 3, 1, 2, 4] (every permutation is unique and determined for the pais epoch and seed)
    indices = np.random.default_rng(np.random.SeedSequence([int(seed), int(epoch)])).permutation(len(motion_dataset))

    # load the samples with the desired order
    def generate():
        for index in indices:
            sample = motion_dataset.tf_getitem(int(index))
            yield { "input": sample["pcd_frames"].astype("float32"),
                    "target": sample["skel_frames"].astype("float32"),
                    }

    # return the dataset for the epoch
    return (tf.data.Dataset.from_generator(generate, output_signature=output_signature)
            .batch(batch_size)
            .prefetch(tf.data.AUTOTUNE)
        )
