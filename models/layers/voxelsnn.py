import torch
import torch.nn as nn
import torch.nn.functional as F

from timm.models import create_model
from spikingjelly.activation_based import neuron, functional, surrogate, layer

class VOXELSNN(nn.Module):
    def __init__(self, cfg, is_test=False):
        super().__init__()
        self.cfg = cfg
        self.T = cfg.timestep
        self.voxel_shape = cfg.voxel_shape

        if 'vox_spikeformer' in cfg.base_model_variant:
            self.base_model = create_model(cfg.base_model_variant,
                                           num_classes = cfg.classes,
                                           spike_mode = cfg.spike_mode,
                                           voxel_shape = cfg.voxel_shape,
                                           embed_dims = cfg.embed_dims,
                                           num_heads = cfg.num_heads,
                                           mlp_ratios = cfg.mlp_ratios,
                                           depths = cfg.depths)
            if self.T != 1:
                functional.set_step_mode( self.base_model, step_mode='m')
                if cfg.spike_mode == 'if':
                    functional.set_backend(self.base_model, 'cupy', neuron.IFNode)
                elif cfg.spike_mode == 'lif':
                    functional.set_backend(self.base_model, 'cupy', neuron.LIFNode)
            else:
                functional.set_step_mode( self.base_model, step_mode='s')
        elif 'spiking_resnet' in cfg.base_model_variant:
            self.base_model = create_model(cfg.base_model_variant)
            self.base_model.num_features = self.base_model.fc.in_features
            
            if cfg.head_type == 'mlp':
                from models.layers.head import MLPHead
                cls_head = MLPHead(self.base_model.num_features, cfg.classes, cfg.mlp_mid_channels, cfg.mlp_dropout_ratio)
            elif cfg.head_type == 'linear':
                cls_head = layer.Linear(self.base_model.num_features, cfg.classes)
            else:
                raise ValueError('cfg.head_type is not defined!')
            
            self.base_model.fc = cls_head
            if self.T != 1:
                functional.set_step_mode( self.base_model, step_mode='m')
                functional.set_backend(self.base_model, 'cupy', neuron.IFNode)
            else:
                functional.set_step_mode( self.base_model, step_mode='s')

        self.loss_ce = nn.CrossEntropyLoss()

    def get_loss_acc(self, pred, gt, smoothing=True):
        gt = gt.contiguous().view(-1).long()

        if smoothing:
            eps = 0.2
            n_class = pred.size(1)

            one_hot = torch.zeros_like(pred).scatter(1, gt.view(-1, 1), 1)
            one_hot = one_hot * (1 - eps) + (1 - one_hot) * eps / (n_class - 1)
            log_prb = F.log_softmax(pred, dim=1)

            loss_cls = -(one_hot * log_prb).sum(dim=1).mean()
        else:
            loss_cls = self.loss_ce(pred, gt.long())

        pred = pred.argmax(-1)
        acc = (pred == gt).sum() / float(gt.size(0))

        return loss_cls, acc * 100
    
    def point_cloud_to_voxel(self, point_cloud, voxel_shape):
        # 获取批次大小和点的数量
        B, N, _ = point_cloud.shape

        # 计算点云数据中的最小和最大坐标
        min_coords = torch.min(point_cloud, dim=1)[0].reshape(B, 1, 3)
        max_coords = torch.max(point_cloud, dim=1)[0].reshape(B, 1, 3)

        center_coords = (min_coords + max_coords) / 2

        max_dim = torch.max(max_coords - min_coords)

        # 计算每个体素的尺寸
        voxel_step = (max_dim.repeat(1, 1, 3)) / torch.tensor(voxel_shape, dtype=torch.float32).cuda()

        # 初始化体素网格
        voxel_grid = torch.zeros((B,) + voxel_shape, dtype=torch.bool).cuda()

        # 将点云中的点映射到体素网格中
        grid_center = torch.tensor(voxel_shape, dtype=torch.float32).cuda() / 2
        voxel_indices = ((point_cloud - center_coords) / voxel_step + grid_center).long()
        voxel_indices = torch.clamp(voxel_indices, torch.tensor((0, 0, 0)).cuda(), torch.tensor(voxel_shape).cuda() - 1)
        
        # 为每个批次中的点设置体素值为 True
        for b in range(B):
            voxel_grid[b, voxel_indices[b, :, 0], voxel_indices[b, :, 1], voxel_indices[b, :, 2]] = True

        return voxel_grid
    
    def forward(self, pc, hook=None):

        voxels = self.point_cloud_to_voxel(pc, tuple(self.voxel_shape)).float().unsqueeze(1)
        if self.T != 1:
            voxels = voxels.unsqueeze(0).repeat(self.T, 1, 1, 1, 1, 1)
        out = self.base_model(voxels)
        if self.T != 1:
            out = out.mean(0)

        if hook is not None:
            hook["pc"] = pc.detach()
            hook["vox"] = voxels.detach()

        # print("out", out.shape)

        return out, hook


# import torchinfo
# from layers import vox_spikeformer
# if __name__ == '__main__':

#     T = 2

#     base_model = create_model("vox_spikeformer",
#                                 num_classes = 40,
#                                 spike_mode = "if",
#                                 voxel_shape = [48,48,48],
#                                 embed_dims = 256,
#                                 num_heads = 8,
#                                 mlp_ratios = 4,
#                                 depths = 2)
#     print(base_model)
#     if T != 1:
#         functional.set_step_mode( base_model, step_mode='m')
#         functional.set_backend(base_model, 'cupy', neuron.IFNode)
#         print(            
#         str(
#             torchinfo.summary(
#                 base_model, (T, 1, 1024, 32, 32, 32) # T B C W H
#                 )
#             )
#         )
#     else:
#         functional.set_step_mode( base_model, step_mode='s')
#         print(            
#         str(
#             torchinfo.summary(
#                 base_model, (1, 1, 32, 32, 32) # B C W H
#                 )
#             )
#         )
    

