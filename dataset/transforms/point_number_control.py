from typing import Literal, Tuple, Union

import numpy as np

from dataset.transforms.base import BaseTransform

class PointDuplicator(BaseTransform):
    def __init__(self,
                 target_num_points: int,
                 noise_std: float = 0.005,
                 online_mode: bool = False
                 ):
        """Set the minimum point count and noise used for duplicated points."""
        super().__init__(online_mode)
        self.noise_std         = noise_std
        self.target_num_points = target_num_points
    
    def transform(self, input: dict):
        """Upsample sparse frames by duplicating points with coordinate noise."""
        pcd_frames: Tuple[np.ndarray] = input['pcd_frames']
        upsampled_frames              = []
        for pcd_frame in pcd_frames:
            num_points = pcd_frame.shape[0]
            if num_points >= self.target_num_points:
                upsampled_frames.append(pcd_frame)
                continue
            if num_points == 0:
                raise ValueError("The point cloud frame is empty.")
            duplicate_idx    = np.random.choice(num_points, self.target_num_points - num_points, replace=True)
            duplicate_points = pcd_frame[duplicate_idx]
            
            duplicate_points = duplicate_points.copy()
            rand_shift       = np.random.normal(0, self.noise_std, size=(duplicate_points.shape[0], 3))
            rand_shift       = np.clip(rand_shift, -0.01, 0.01)
            duplicate_points[:, :3] += rand_shift.astype(duplicate_points.dtype)
            
            
            upsampled_frame = np.concatenate([pcd_frame, duplicate_points], axis=0)
            upsampled_frames.append(upsampled_frame)
            
        input['pcd_frames'] = tuple(upsampled_frames)
        return input

    def transform_online(self, input: dict):
        """Upsample only the recent point-cloud frames."""
        pcd_frames: Tuple[np.ndarray] = input['pcd_frames']
        num_recent_frames             = input.get('num_recent_frames', 1)
        recent_frames                 = pcd_frames[-num_recent_frames:]
        
        upsampled_recent_frames = []
        for recent_frame in recent_frames:
            num_points = recent_frame.shape[0]
            if num_points >= self.target_num_points:
                upsampled_recent_frames.append(recent_frame)
                continue
            if num_points == 0:
                raise ValueError("The point cloud frame is empty.")
            duplicate_idx    = np.random.choice(num_points, self.target_num_points - num_points, replace=True)
            duplicate_points = recent_frame[duplicate_idx]
            
            duplicate_points = duplicate_points.copy()
            noise            = np.random.normal(0, self.noise_std, size=(duplicate_points.shape[0], 3))
            duplicate_points[:, :3] += noise.astype(duplicate_points.dtype)
            upsampled_frame = np.concatenate([recent_frame, duplicate_points], axis=0)
            upsampled_recent_frames.append(upsampled_frame)
        
        input['pcd_frames'] = pcd_frames[:-num_recent_frames] + tuple(upsampled_recent_frames)
        return input
    
class PointSortAndClip(BaseTransform):
    def __init__(self,
                 target_num_points: int,
                 sort_dim: Union[int, Tuple[int,]],
                 sort_order: Literal['asc', 'desc'],
                 sort_effective: bool = False,
                 online_mode: bool = False,
                 ):
        """Configure point ranking, clipping, and output ordering."""
        super().__init__(online_mode)
        # Normalize sort_dim to a tuple of ints
        if isinstance(sort_dim, int):
            self.sort_dims = (sort_dim,)
        else:
            self.sort_dims = tuple(sort_dim)
        # Ascending or descending
        self.sort_order        = 1 if sort_order == "asc" else -1
        self.sort_effective    = sort_effective
        self.target_num_points = target_num_points

    def _sort_and_clip(self, frame: np.ndarray) -> np.ndarray:
        # Prepare keys for lexsort: reversed dims so that first dim is primary
        """Select the highest-ranked points and optionally restore their input order."""
        keys           = [self.sort_order * frame[:, d] for d in reversed(self.sort_dims)]
        sorted_indices = np.lexsort(keys)

        # Clip and optionally preserve original ordering
        selected = sorted_indices[: self.target_num_points]
        if self.sort_effective:
            return frame[selected]
        else:
            # Preserve original spatial order among selected points
            selected_in_order = np.sort(selected)
            return frame[selected_in_order]

    def transform(self, input: dict):
        """Sort and clip the points in every frame."""
        pcd_frames: Tuple[np.ndarray, ...] = input['pcd_frames']
        # Apply sorting and clipping to all frames
        result_frames       = [self._sort_and_clip(frame) for frame in pcd_frames]
        input['pcd_frames'] = tuple(result_frames)
        return input

    def transform_online(self, input: dict):
        """Sort and clip the points in recent frames only."""
        pcd_frames: Tuple[np.ndarray, ...] = input['pcd_frames']
        num_recent_frames                  = input.get('num_recent_frames', 1)
        recent                             = pcd_frames[-num_recent_frames:]

        # Apply sorting and clipping only to recent frames
        clipped_recent      = [self._sort_and_clip(frame) for frame in recent]
        input['pcd_frames'] = pcd_frames[:-num_recent_frames] + tuple(clipped_recent)
        return input
