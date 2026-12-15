import tensorflow as tf
import numpy as np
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
    def __init__(self, train_info, data_root, data_prefix, pipeline, collect_stat=False,
                 *, skip_incomplete_windows=False):
        """Optionally exclude windows lacking the loader's full recording history."""
        super().__init__(
            info_path       = train_info,
            data_root       = data_root,
            data_prefix     = data_prefix,
            pipeline        = pipeline,
            collect_stat    = collect_stat,
            sequence_length = _required_history(pipeline, skip_incomplete_windows),
        )
        self.collect_stat = collect_stat

    def output_signature(self):
        print(f'\nDataset with length {self.__len__()} is initialised')
        print('----- * * * -----')
        for idx in range(self.__len__()):
            data_sample       = self.tf_getitem(idx) # error comes from this call
            input_shape  = data_sample['pcd_frames_shape']
            output_shape = data_sample['skel_frames_shape']
            break
        return {"input":  tf.TensorSpec(shape = input_shape,  dtype = tf.float32),
                "target": tf.TensorSpec(shape = output_shape, dtype = tf.float32)}

    def gen(self): 
        for idx in range(self.__len__()):
            data_sample       = self.tf_getitem(idx)
            yield {"input": data_sample['pcd_frames'].astype('float32'), 
                   "target": data_sample['skel_frames'].astype('float32')}

class TfDatasetGeneratorStat(MotionDataset):
    def __init__(self, train_info, data_root, data_prefix, pipeline, collect_stat=False,
                 *, skip_incomplete_windows=False):
        """Optionally exclude windows lacking the loader's full recording history."""
        super().__init__(
            info_path       = train_info,
            data_root       = data_root,
            data_prefix     = data_prefix,
            pipeline        = pipeline,
            collect_stat    = collect_stat,
            sequence_length = _required_history(pipeline, skip_incomplete_windows),
        )
        self.collect_stat = collect_stat

    def output_signature(self):
        print('----- * * * -----')
        print(f'\nDataset with length {self.__len__()} is initialised')
        print('----- * * * -----')
        for idx in range(self.__len__()):
            data_sample  = self.tf_getitem(idx) # error comes from this call
            input_shape  = data_sample['subject_shape']
            output_shape = data_sample['bone_lenghts_shape']
            break
        return {'subject':  tf.TensorSpec(shape = input_shape, dtype = tf.int32),
                'bone_lengths': tf.TensorSpec(shape = output_shape, dtype = tf.float32)}

    def gen(self): 
        for idx in range(self.__len__()):
            data_sample       = self.tf_getitem(idx)
            yield {'subject': data_sample['subject'].astype(np.int32), 
                   'bone_lengths': data_sample['bone_lengths'].astype(np.float32)}


