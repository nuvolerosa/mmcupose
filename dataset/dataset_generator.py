import tensorflow as tf
from dataset.data_preprocessing import MotionDataset


def _required_history(pipeline, skip_incomplete_windows):
    """Use full loader history only when incomplete-window filtering is enabled."""
    if not skip_incomplete_windows:
        return 1
    if not pipeline or pipeline[0].get("type") != "LoadMultiFrameFromH5":
        raise ValueError("Window filtering requires LoadMultiFrameFromH5 as the first transform")
    num_frames = int(pipeline[0]["num_frames"])
    backup_frames = int(pipeline[0].get("backup_frames", 0))
    if num_frames < 1 or backup_frames < 0:
        raise ValueError("num_frames must be positive and backup_frames must be nonnegative")
    return num_frames + backup_frames


class TfDatasetGenerator(MotionDataset):
    def __init__(self, train_info, data_root, data_prefix, pipeline,
                 *, skip_incomplete_windows=False):
        """Optionally exclude windows lacking the loader's full recording history."""
        super().__init__(
            info_path       = train_info,
            data_root       = data_root,
            data_prefix     = data_prefix,
            pipeline        = pipeline,
            sequence_length = _required_history(pipeline, skip_incomplete_windows),
        )

    def output_signature(self):
        """Infer TensorFlow input and target shapes from the first window."""
        print(f'\nDataset with length {len(self)} is initialised')
        print('----- * * * -----')
        sample = self.tf_getitem(0)
        return {
            "input": tf.TensorSpec(shape=sample["pcd_frames_shape"], dtype=tf.float32),
            "target": tf.TensorSpec(shape=sample["skel_frames_shape"], dtype=tf.float32),
        }

    def gen(self):
        """Yield paired float32 inputs and targets in dataset-index order."""
        for idx in range(self.__len__()):
            data_sample       = self.tf_getitem(idx)
            yield {"input": data_sample['pcd_frames'].astype('float32'), 
                   "target": data_sample['skel_frames'].astype('float32')}
