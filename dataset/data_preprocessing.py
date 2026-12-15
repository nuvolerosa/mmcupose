 # libraries
import os
import numpy as np
from copy import copy, deepcopy
from pathlib import Path
import pickle
# func for tranformation pipeline
from dataset.transforms.loading import LoadMultiFrameFromH5
from dataset.transforms.transform import RandomFrameDrop
from dataset.transforms.sequence_clip import SequenceClip
from dataset.transforms.skel_filter import SkeletonKeypointFilter
from dataset.transforms.coord_trans import SkeletonCoordinateTransform
from dataset.transforms.coord_trans import PointCloudCoordinateTransform
from dataset.transforms.point_number_control import PointDuplicator
from dataset.transforms.transform import RandomTransform
from dataset.transforms.point_number_control import PointSortAndClip
from dataset.transforms.point_value_control import NormalizePointAttr
from dataset.transforms.point_value_control import AddRangeDimension

class MotionDataset:
    def __init__(self,
                 info_path: str,
                 data_root: str,
                 data_prefix: dict, # e.g. {'pcd': 'mmwave_filtered', 'skel': 'skeleton'}
                 pipeline: list,
                 sequence_length: int = 1,
                 allow_pad_sequence: bool = False,
                 collect_stat: bool = False
                 ):
        self.info_path = Path(os.path.join(data_root, info_path))
        self.data_root = Path(data_root)
        self.data_prefix = copy(data_prefix)

        assert self.info_path.exists(), f'{self.info_path} does not exist.'
        assert self.data_root.exists(), f'{self.data_root} does not exist.'
        
        self.sequence_length = sequence_length
        self.allow_pad_sequence = allow_pad_sequence
        self.collect_stat = collect_stat
        
        with open(self.info_path, 'rb') as f:
            self.info: list = pickle.load(f)

        self.cum_frames, self.file_names = self._build_global_idx_to_file_table()
        self.total_frames = self.cum_frames[-1] if self.cum_frames.size > 0 else 0

        self.p = pipeline
        # info_train.pkl → train pipeline; val/test/seen/unseen → test pipeline
        stem = Path(info_path).stem  # e.g. info_train, info_unseen_test
        if stem == "info_train" or stem.endswith("_train"):
            self.p_type = "train"
        elif (
            stem in ("info_test", "info_val", "info_seen", "info_unseen")
            or "unseen" in stem
            or stem.endswith("_test")
            or stem.endswith("_val")
        ):
            self.p_type = "test"
        else:
            raise ValueError(
                f"Cannot infer pipeline type from info file {info_path!r} "
                f"(expected info_train / info_val / info_test / info_seen / info_unseen*)"
            )

    def _build_pipeline(self, pipeline: list):
        transforms = []
        for p in pipeline:
            if isinstance(p, dict):
                transforms.append(TRANSFORMS.build(p))
            elif isinstance(p, BaseTransform):
                transforms.append(p)
            else:
                raise TypeError(f"Pipeline item {p} is not a valid transform.")
    
    def _build_global_idx_to_file_table(self):
        cum_list = []
        file_lists = {modality: [] for modality in list(self.data_prefix.keys())} # {'pcd': [], 'skel': []}
        total_frames = 0
        for info_single in self.info:
            if isinstance(info_single['frame_count'], dict):
                info_single['frame_count'] = info_single['frame_count'][self.data_prefix['pcd']]
            frame_count = info_single['frame_count']
            if self.sequence_length > 1 and not self.allow_pad_sequence:
                valid_frames = max(frame_count - (self.sequence_length - 1), 0)
            else:
                valid_frames = frame_count
            total_frames += valid_frames
            cum_list.append(total_frames)
            for modality in list(self.data_prefix.keys()):
                file_lists[modality].append(os.path.join(self.data_root, self.data_prefix[modality], info_single[f'{self.data_prefix[modality]}_path']))
        cum_frames = np.array(cum_list, dtype=np.int64)
        file_names = {modality: np.array(file_lists[modality]) for modality in list(self.data_prefix.keys())}
        return cum_frames, file_names
    
    def get_info_by_global_idx(self, global_idx: int):
        if global_idx < 0 or global_idx >= self.total_frames:
            raise IndexError(f"global_idx {global_idx} is out of bounds [0, {self.total_frames})")
        
        file_idx = np.searchsorted(self.cum_frames, global_idx, side='right')
        info: dict = deepcopy(self.info[file_idx])

        if file_idx == 0:
            valid_local_idx = global_idx
        else:
            valid_local_idx = global_idx - self.cum_frames[file_idx - 1]
        
        if self.sequence_length > 1 and not self.allow_pad_sequence:
            local_idx = valid_local_idx + (self.sequence_length - 1)
        else:
            local_idx = valid_local_idx
        
        if "snippets" in info:
            assert len(info["snippets"]) == 1, "Only one snippet is supported for now."
            snippet = info["snippets"][0]
            local_idx += snippet[0]
        
        info.update({
            "global_idx": global_idx,
            "local_idx": local_idx,
            "data_file": {f'{modality}': self.file_names[modality][file_idx] for modality in list(self.data_prefix.keys())}
        })

        return info
    
    def __len__(self):
        return self.total_frames

    def preprocessing_pipeline(self, info_global):

        if self.p_type == 'train':
            # Initialize transformations
            trf0  = LoadMultiFrameFromH5(self.p[0]['load_pcd_dim'], 
                                        self.p[0]['num_frames'], 
                                        self.p[0]['backup_frames'], 
                                        empty_frame_op = self.p[0]['empty_frame_op'])
            trf1  = RandomFrameDrop(self.p[1]['drop_prob'], 
                                    self.p[1]['max_drop'])
            trf2  = SequenceClip(mode           = self.p[2]['mode'], 
                                sequence_length = self.p[2]['sequence_length'])
            trf3  = SkeletonKeypointFilter(keypoints_involved = self.p[3]['keypoints_involved'])
            trf4  = SkeletonCoordinateTransform(tran_xyz = self.p[4]['tran_xyz'])
            trf5  = PointCloudCoordinateTransform(tran_xyz = self.p[5]['tran_xyz'])
            trf6  = RandomTransform(transform_prob  = self.p[6]['transform_prob'], 
                                    sigma_xyz       = self.p[6]['sigma_xyz'], 
                                    max_d_xyz       = self.p[6]['max_d_xyz'])
            trf7  = PointDuplicator(target_num_points = self.p[7]['target_num_points'])
            trf8  = PointSortAndClip(target_num_points  = self.p[8]['target_num_points'], 
                                    sort_dim            = self.p[8]['sort_dim'],
                                    sort_order          = self.p[8]['sort_order'])        
            trf9  = NormalizePointAttr(attr_indices = self.p[9]['attr_indices'],
                                       means        = self.p[9]['means'],
                                       stds         = self.p[9]['stds'])
            trf10 = AddRangeDimension(insert_idx = self.p[10]['insert_idx'])
            # Apply transformations
            out  = trf10(trf9(trf8(trf7(trf6(trf5(trf4(trf3(trf2(trf1(trf0(info_global)))))))))))
        if self.p_type == 'test':
            # Initialize transformations
            trf0  = LoadMultiFrameFromH5(self.p[0]['load_pcd_dim'], 
                                        self.p[0]['num_frames'], 
                                        self.p[0]['backup_frames'], 
                                        empty_frame_op = self.p[0]['empty_frame_op'])
            trf1  = SequenceClip(mode           = self.p[1]['mode'], 
                                sequence_length = self.p[1]['sequence_length'])
            trf2  = SkeletonKeypointFilter(keypoints_involved = self.p[2]['keypoints_involved'])
            trf3  = SkeletonCoordinateTransform(tran_xyz = self.p[3]['tran_xyz'])
            trf4  = PointCloudCoordinateTransform(tran_xyz = self.p[4]['tran_xyz'])
            trf5  = PointDuplicator(target_num_points   = self.p[5]['target_num_points'])
            trf6  = PointSortAndClip(target_num_points  = self.p[6]['target_num_points'], 
                                     sort_dim           = self.p[6]['sort_dim'],
                                     sort_order         = self.p[6]['sort_order'])        
            trf7  = NormalizePointAttr(attr_indices    = self.p[7]['attr_indices'],
                                       means           = self.p[7]['means'],
                                       stds            = self.p[7]['stds'])
            trf8 = AddRangeDimension(insert_idx = self.p[8]['insert_idx'])
            # Apply transformations
            out = trf0(info_global)
            out = trf1(out)
            out = trf2(out)
            out = trf3(out) 
            out = trf4(out) 
            out = trf5(out)
            out = trf6(out)
            out = trf7(out) 
            out = trf8(out)
        return out

    def tf_getitem(self, idx):
        if self.collect_stat:
            gloabl_idx      = self.get_info_by_global_idx(idx)
            item            = self.preprocessing_pipeline(gloabl_idx)
            subject         = np.stack(item['subject'], axis = 0)
            bone_lengths    = np.stack(item['bone_lengths'], axis = 0)
            dataset_element = {'subject': subject,
                                'bone_lengths': bone_lengths,
                                'subject_shape': subject.shape,
                                'bone_lenghts_shape': bone_lengths.shape}

        if not self.collect_stat:
            gloabl_idx  = self.get_info_by_global_idx(idx)
            item        = self.preprocessing_pipeline(gloabl_idx)
            pcd_frames  = np.stack(item["pcd_frames"], axis = 0)
            skel_frames = np.stack(item["skel_frames"], axis = 0)
            dataset_element = {"pcd_frames" : pcd_frames, 
                    "skel_frames": skel_frames,
                    "pcd_frames_shape" : pcd_frames.shape,
                    "skel_frames_shape" : skel_frames.shape}
        return dataset_element

if __name__ == "__main__":

    motion_dataset = MotionDataset(train_info, data_root, data_prefix, tp)
    for idx in range(motion_dataset.__len__()):
        data_sample = motion_dataset.tf_getitem(idx)
        break




