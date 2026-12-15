from typing import List, Tuple

import numpy as np

from dataset.transforms.base import BaseTransform


class SkeletonKeypointFilter(BaseTransform):
    def __init__(self, keypoints_involved: List[int], online_mode: bool = False):
        """Select the joints to retain and their output order."""
        super().__init__(online_mode)
        self.keypoints_involved = keypoints_involved

    def get_sub_skeleton(self, skel_frame: np.ndarray):
        """Extract the requested joints from a flattened skeleton."""
        selected = []
        for joint in self.keypoints_involved:
            start = joint * 3
            selected.extend(skel_frame[start : start + 3].copy())

        return np.array(selected)

    def transform(self, input: dict):
        """Retain the selected joints in every skeleton frame."""
        skel_frames: Tuple[np.ndarray] = input["skel_frames"]
        filtered_skel_frames           = []
        for skel_frame in skel_frames:
            sub_skeleton = self.get_sub_skeleton(skel_frame)
            filtered_skel_frames.append(sub_skeleton)
        input["skel_frames"] = tuple(filtered_skel_frames)
        return input
