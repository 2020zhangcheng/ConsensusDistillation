import numpy as np
import torch.nn as nn

from .voxel_backbone import (
    HeightCompression, MeanVFE, VoxelBackBone8x, VoxelSetAbstraction
)


class pv_backbone(nn.Module):
    """3D voxel-point backbone adapted from OpenPCDet PV-RCNN."""

    def __init__(self, model_cfg):
        super().__init__()

        voxel_size = model_cfg.DATA_PROCESSOR[-1]['VOXEL_SIZE']
        point_cloud_range = np.asarray(model_cfg.DATA_CONFIG.POINT_CLOUD_RANGE)
        grid_size = (point_cloud_range[3:6] - point_cloud_range[0:3]) / np.array(voxel_size)
        input_channels = len(model_cfg.DATA_CONFIG.POINT_FEATURE_ENCODING.src_feature_list)

        self.vfe = MeanVFE()
        self.backbone_3d = VoxelBackBone8x(model_cfg, input_channels, grid_size.astype(np.int64))
        self.to_bev = HeightCompression(model_cfg.MODEL.MAP_TO_BEV)
        self.vsa = VoxelSetAbstraction(
            model_cfg=model_cfg.MODEL.PFE,
            voxel_size=voxel_size,
            point_cloud_range=point_cloud_range,
            num_bev_features=model_cfg.MODEL.MAP_TO_BEV.BEV_OUTPUT_FEATURES,
            num_rawpoint_features=input_channels,
        )

    def forward(self, batch_dict):
        batch_dict = self.vfe(batch_dict)
        batch_dict = self.backbone_3d(batch_dict)
        batch_dict = self.to_bev(batch_dict)
        batch_dict = self.vsa(batch_dict)
        return batch_dict

