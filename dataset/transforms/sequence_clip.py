from typing import List, Literal

import numpy as np

from dataset.transforms.base import BaseTransform

class SequenceClip(BaseTransform):
    def __init__(self,
                 mode: Literal['first', 'last'],
                 sequence_length: int
                 ):
        """Configure the frame-selection mode and output sequence length."""
        super().__init__()
        self.mode = mode
        if self.mode not in ['first', 'last']:
            raise ValueError(f'Invalid mode {self.mode} for SequenceClip; use first or last.')
        self.sequence_length = sequence_length
    
    def transform(self, input: dict):
        """Select the first or last chronological radar and skeleton frames."""
        pcd_frames: List[np.ndarray]  = input['pcd_frames']
        skel_frames: List[np.ndarray] = input['skel_frames']
        assert len(pcd_frames) == len(skel_frames)
        assert len(pcd_frames) >= self.sequence_length
        
        if self.mode == 'first':
            selected_frame_indices = np.arange(self.sequence_length)
        elif self.mode == 'last':
            selected_frame_indices = np.arange(len(pcd_frames) - self.sequence_length, len(pcd_frames))
        else:
            raise ValueError(f'Invalid mode {self.mode} for SequenceClip.')

        pcd_frames  = [pcd_frames[i] for i in selected_frame_indices]
        skel_frames = [skel_frames[i] for i in selected_frame_indices]
        
        input['pcd_frames']  = pcd_frames
        input['skel_frames'] = skel_frames
        return input
    
