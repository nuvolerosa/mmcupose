from pathlib import Path

import numpy as np

def init_anchors(xyz_range=[-0.3, -0.3, -0.3, 0.3, 0.3, 2.1],
                 xyz_interval=[0.3, 0.3, 0.3]):
    x_min, y_min, z_min, x_max, y_max, z_max    = xyz_range
    x_voxel_size                                = int(round((x_max - x_min) / xyz_interval[0]) + 1)
    y_voxel_size                                = int(round((y_max - y_min) / xyz_interval[1]) + 1)
    z_voxel_size                                = int(round((z_max - z_min) / xyz_interval[2]) + 1)
    centroids                                   = np.zeros((z_voxel_size, y_voxel_size, x_voxel_size, 3), dtype=np.float32)
    for z_no in range(z_voxel_size):
        for y_no in range(y_voxel_size):
            for x_no in range(x_voxel_size):
                lx                              = x_min + x_no * xyz_interval[0]
                ly                              = y_min + y_no * xyz_interval[1]
                lz                              = z_min + z_no * xyz_interval[2]
                centroids[z_no, y_no, x_no, 0]  = lx
                centroids[z_no, y_no, x_no, 1]  = ly
                centroids[z_no, y_no, x_no, 2]  = lz
    return centroids

anchors     = init_anchors(
    xyz_range           = [-0.3, -0.3, -0.9, 0.3, 0.3, 1.5],
    xyz_interval        = [0.3, 0.3, 0.3]
)
output_path = (Path(__file__).resolve().parents[1] / "models" / "model_design" /
               "blocks" / "template_points.npy")
np.save(output_path, anchors)
