import torch
import torch.nn as nn
import numpy as np
from timm.models.layers import trunc_normal_
from timm.models.registry import register_model
import spconv.pytorch as spconv

from models.layers import SparseLayer
from models.layers.NIIFNode import NIIFNode


from spikingjelly.activation_based import neuron, functional, surrogate, layer

def act_snn(act):
    # activation layer
    act = act.lower()
    if act == 'if':
        layer = neuron.IFNode(surrogate_function=surrogate.ATan(), detach_reset=True)
    elif act == 'lif':
        layer = neuron.LIFNode(tau=2.0, v_threshold=0.5, detach_reset=True)
    elif act == 'klif':
        layer = neuron.KLIFNode(surrogate_function=surrogate.ATan(), detach_reset=True)
    elif act == 'qif':
        layer = neuron.QIFNode(surrogate_function=surrogate.ATan(), detach_reset=True)
    elif act == 'niif':
        layer = NIIFNode(surrogate_function=surrogate.ATan(),mu=0.0,sigma=0.2, detach_reset=True)
    else:
        raise NotImplementedError('activation layer [%s] is not found' % act)
    return layer

class MS_PatchEmbed(nn.Module):
    def __init__(
        self,
        in_channels=1,
        voxel_shape=[32,32,32],
        embed_dims=256,
        spike_mode="if",
        patch_size=8, 
        pooling_stat="1111"
    ):
        super().__init__()
        self.pooling_stat = pooling_stat
        self.C = in_channels
        self.H, self.W, self.D = voxel_shape[0] // patch_size, voxel_shape[1] // patch_size, voxel_shape[2] // patch_size
        self.num_patches = self.H * self.W * self.D

        self.proj_conv = SparseLayer.SpConv3d(in_channels, embed_dims // 8, kernel_size=3, stride=1, padding=1, bias=False)
        self.proj_bn = SparseLayer.SpBatchNorm(embed_dims // 8)
        self.proj_sn =  SparseLayer.SpNode(spike_mode)

        self.proj_conv1 = SparseLayer.SpConv3d(embed_dims // 8, embed_dims // 4, kernel_size=3, stride=1, padding=1, bias=False)
        # self.proj_conv1 = SparseLayer.SpConv3d(embed_dims // 4, embed_dims // 2, kernel_size=1)
        self.proj_bn1 = SparseLayer.SpBatchNorm(embed_dims // 4)
        self.proj_sn1 =  SparseLayer.SpNode(spike_mode)
        self.maxpool1 = SparseLayer.SpMaxPool3d(kernel_size=3, stride=2, padding=1, dilation=1)

        self.proj_conv2 = SparseLayer.SpConv3d(embed_dims // 4, embed_dims // 2, kernel_size=3, stride=1, padding=1, bias=False)
        # self.proj_conv2 = SparseLayer.SpConv3d(embed_dims // 2, embed_dims, kernel_size=1)
        self.proj_bn2 = SparseLayer.SpBatchNorm(embed_dims // 2)
        self.proj_sn2 =  SparseLayer.SpNode(spike_mode)
        self.maxpool2 = SparseLayer.SpMaxPool3d(kernel_size=3, stride=2, padding=1, dilation=1)
        # self.avgpool2 = SparseLayer.SpAvgPool3d(kernel_size=3, stride=2, padding=1, dilation=1)
  
        self.proj_conv3 = SparseLayer.SpConv3d(embed_dims // 2, embed_dims, kernel_size=3, stride=1, padding=1, bias=False)
        # self.proj_conv3 = SparseLayer.SpConv3d(embed_dims // 2, embed_dims, kernel_size=1)
        self.proj_bn3 = SparseLayer.SpBatchNorm(embed_dims)
        self.proj_sn3 =  SparseLayer.SpNode(spike_mode)
        self.maxpool3 = SparseLayer.SpMaxPool3d(kernel_size=3, stride=2, padding=1, dilation=1)
        # self.avgpool3 = SparseLayer.SpAvgPool3d(kernel_size=3, stride=2, padding=1, dilation=1)
        
        self.rpe_conv = SparseLayer.SpSubMConv3d(embed_dims, embed_dims, kernel_size=3, stride=1, padding=1, bias=False)
        self.rpe_bn = SparseLayer.SpBatchNorm(embed_dims)
        self.rpe_sn =  SparseLayer.SpNode(spike_mode)
    
    def forward(self, x):
        # T, B, _, H, W = x.shape

        ############################################
        # × 3
        # print("x1", x[0].features.shape)
        # print("x0 1", x[0].features.shape)
        # print("x0 2", x[1].features.shape)
        # print("x0 3", x[2].features.shape)
        # print("x0 4", x[3].features.shape)
        x = self.proj_conv(x)  # have some fire value
        x = self.proj_bn(x)
        x = self.proj_sn(x)
        # print("x2", x[0].features.shape)

        # x = self.maxpool(x)

        # print("x3", x.features.shape)
        # print("x1 1", x[0].features.shape)
        # print("x1 2", x[1].features.shape)
        # print("x1 3", x[2].features.shape)
        # print("x1 4", x[3].features.shape)

        x = self.proj_conv1(x)

        # print("x2 1", x[0].features.shape)
        # print("x2 2", x[1].features.shape)
        # print("x2 3", x[2].features.shape)
        # print("x2 4", x[3].features.shape)

        x = self.proj_bn1(x)
        x = self.proj_sn1(x)

        # print("x3 1", x[0].features.shape)
        # print("x3 2", x[1].features.shape)
        # print("x3 3", x[2].features.shape)
        # print("x3 4", x[3].features.shape)
        # if self.pooling_stat[2] == "1":
        
        # if self.pooling_stat[1] == "1":
        #     x = self.maxpool1(x)

        # print("x4", x[0].features.shape)

        x = self.proj_conv2(x)
        x = self.proj_bn2(x)
        x = self.proj_sn2(x)
        x = self.maxpool2(x)

        x = self.proj_conv3(x)
        x = self.proj_bn3(x)
        x = self.proj_sn3(x)
        x = self.maxpool3(x)
        
        # ############################################
        # x = self.proj_conv3(x)
        # x = self.proj_bn3(x)
        # x = self.proj_sn3(x)
        ########## 代替  pos#########

        #  MS  ResNet
        x_feat = x   

        x = self.rpe_sn(x)
        x = self.rpe_conv(x)
        x = self.rpe_bn(x)

        x = SparseLayer.sp_add(x, x_feat)

        return x 

class MS_SA_Conv(nn.Module):
    def __init__(
        self,
        dim,
        num_heads=8,
        spike_mode="if"

    ):
        super().__init__()
        assert (
            dim % num_heads == 0
        ), f"dim {dim} should be divided by num_heads {num_heads}."
        self.dim = dim

        self.num_heads = num_heads

        self.shortcut_sn = SparseLayer.SpNode(spike_mode)

        self.scale = 0.125
        self.q_conv = SparseLayer.SpConv3d(dim, dim, kernel_size=1, stride=1, bias=False)
        self.q_bn = SparseLayer.SpBatchNorm(dim)
        self.q_sn = SparseLayer.SpNode(spike_mode)

        self.k_conv = SparseLayer.SpConv3d(dim, dim, kernel_size=1, stride=1, bias=False)
        self.k_bn = SparseLayer.SpBatchNorm(dim)
        self.k_sn = SparseLayer.SpNode(spike_mode)

        self.v_conv = SparseLayer.SpConv3d(dim, dim, kernel_size=1, stride=1, bias=False)
        self.v_bn = SparseLayer.SpBatchNorm(dim)
        self.v_sn = SparseLayer.SpNode(spike_mode)

        # self.attn_sn = SparseLayer.SpNode(spike_mode)

        self.talking_heads_sn = act_snn(spike_mode)

        self.proj_conv = SparseLayer.SpConv3d(dim, dim, kernel_size=1, stride=1)
        self.proj_bn = SparseLayer.SpBatchNorm(dim)
        self.proj_sn = SparseLayer.SpNode(spike_mode)

        # self.softmax = nn.Softmax(dim=-1)

    def forward(self, sp_tensor_t):
        TT = len(sp_tensor_t)

        sp_tensor_t = self.shortcut_sn(sp_tensor_t)

        x_for_qkv = sp_tensor_t
        q_conv_out = self.q_conv(x_for_qkv)
        q_conv_out = self.q_bn(q_conv_out)
        q_conv_out = self.q_sn(q_conv_out)

        k_conv_out = self.k_conv(x_for_qkv)
        k_conv_out = self.k_bn(k_conv_out)
        k_conv_out = self.k_sn(k_conv_out)

        v_conv_out = self.v_conv(x_for_qkv)
        v_conv_out = self.v_bn(v_conv_out)
        v_conv_out = self.v_sn(v_conv_out)

        batch_size = sp_tensor_t[0].batch_size
        NN = sp_tensor_t[0].features.shape[-2]
        CC = sp_tensor_t[0].features.shape[-1]

        new_features_list = []
        for b in range(batch_size):
            q_batch_features_list = []
            k_batch_features_list = []
            v_batch_features_list = []

            for ii in range(TT):
                q_mask = (q_conv_out[ii].indices[:, 0] == b)
                q_batch_features = q_conv_out[ii].features[q_mask]  # (num_voxels_b, C)

                k_mask = (k_conv_out[ii].indices[:, 0] == b)
                k_batch_features = k_conv_out[ii].features[k_mask]  # (num_voxels_b, C)

                v_mask = (v_conv_out[ii].indices[:, 0] == b)
                v_batch_features = v_conv_out[ii].features[v_mask]  # (num_voxels_b, C)

                q_batch_features_list.append(q_batch_features)
                k_batch_features_list.append(k_batch_features)
                v_batch_features_list.append(v_batch_features)
            # (T, num_voxels_b, C)
            q_batch_features_stacked = torch.stack(q_batch_features_list, dim=0)
            k_batch_features_stacked = torch.stack(k_batch_features_list, dim=0)
            v_batch_features_stacked = torch.stack(v_batch_features_list, dim=0)

            N1 = q_batch_features_stacked.shape[-2]
         
            q = (
                q_batch_features_stacked.unsqueeze(-3)  # (T, 1, num_voxels_b, C)
                .reshape(TT, 1, N1, self.num_heads, CC // self.num_heads) # (T, 1, num_voxels_b, h ,C/h)
                .permute(0, 1, 3, 2, 4) #(T, 1, h, num_voxels_b, C/h)
                .contiguous()
                .clone()
            )# TT 1 head N C//h

            k = (
                k_batch_features_stacked.unsqueeze(-3)
                .reshape(TT, 1, N1, self.num_heads, CC // self.num_heads)
                .permute(0, 1, 3, 2, 4)
                .contiguous()
                .clone()
            )# TT 1 head N C//h

            v = (
                v_batch_features_stacked.unsqueeze(-3)
                .reshape(TT, 1, N1, self.num_heads, CC // self.num_heads)
                .permute(0, 1, 3, 2, 4)
                .contiguous()
                .clone()
            )# TT 1 head N C//h

            # 改进模式
            kv = k.mul(v)
            kv = kv.sum(dim=-2, keepdim=True)
            kv = self.talking_heads_sn(kv)
            attn_features = q.mul(kv)

            # 传统方式
            # attn = (q @ k.transpose(-2, -1)) * self.scale
            # attn_features = attn @ v

            new_features_list.append(attn_features)

        new_features = torch.cat(new_features_list, dim=-2) #TT head N C//h

        #[2, 1, 8, 14519, 32] -> [2, 14519, 256]
        new_features = new_features.transpose(-2, -3).reshape(TT, NN, CC).contiguous()
        # print("new_features2", new_features.shape)

        for i in range(len(sp_tensor_t)):
            # print(new_features[i].shape)
            sp_tensor_t[i].replace_feature(new_features[i])

        # ms-shortcut
        sp_tensor_t = self.proj_sn(sp_tensor_t)

        sp_tensor_t = self.proj_bn(self.proj_conv(sp_tensor_t))
        

        return sp_tensor_t
    
class MS_MLP_Conv(nn.Module):
    def __init__(
        self,
        in_features,
        hidden_features=None,
        out_features=None,
        spike_mode="if"
    ):
        super().__init__()
        out_features = out_features or in_features
        hidden_features = hidden_features or in_features
        self.res = in_features == hidden_features
        self.fc1_conv = SparseLayer.SpConv3d(in_features, hidden_features, kernel_size=1, stride=1)
        self.fc1_bn = SparseLayer.SpBatchNorm(hidden_features)
        self.fc1_sn = SparseLayer.SpNode(spike_mode)

        self.fc2_conv = SparseLayer.SpConv3d(
            hidden_features, out_features, kernel_size=1, stride=1
        )
        self.fc2_bn = SparseLayer.SpBatchNorm(out_features)
        self.fc2_sn = SparseLayer.SpNode(spike_mode)

        self.c_hidden = hidden_features
        self.c_output = out_features

    def forward(self, x):
        
        x = self.fc1_sn(x)
        x = self.fc1_conv(x)
        x = self.fc1_bn(x)
        
        x = self.fc2_sn(x)
        x = self.fc2_conv(x)
        x = self.fc2_bn(x)
        
        return x

class Block_Conv(nn.Module):
    def __init__(
        self,
        dim,
        num_heads,
        mlp_ratio=4.0,
        spike_mode="if"
    ):
        super().__init__()
        self.attn = MS_SA_Conv(
            dim,
            num_heads=num_heads,
            spike_mode=spike_mode
        )

        mlp_hidden_dim = int(dim * mlp_ratio)
        self.mlp = MS_MLP_Conv(
            in_features=dim,
            hidden_features=mlp_hidden_dim,
            spike_mode=spike_mode
        )

    def forward(self, x):
        # SpSA
        x_attn= self.attn(x)

        x = SparseLayer.sp_add(x, x_attn)

        x_ = self.mlp(x)
        x = SparseLayer.sp_add(x, x_)

        return x

class VoxelTransformer(nn.Module):
    def __init__(self, num_classes=40, 
                 spike_mode="if",
                 voxel_shape=[32,32,32], 
                 embed_dims=256,
                 num_heads=8,
                 mlp_ratios=4,
                 depths=2):
        super(VoxelTransformer, self).__init__()

        in_channels = 1 
        patch_size = 8
    
        pooling_stat="1000"
        
        self.patch_embed = MS_PatchEmbed(
            in_channels=in_channels,
            voxel_shape=voxel_shape,
            patch_size=patch_size, 
            embed_dims=embed_dims,
            pooling_stat=pooling_stat,
            spike_mode = spike_mode
        )

        self.blocks = nn.ModuleList(
            [
                Block_Conv(
                    dim=embed_dims,
                    num_heads=num_heads,
                    mlp_ratio=mlp_ratios,
                    spike_mode = spike_mode)
                for j in range(depths)
            ]
        )

        self.head_sn = act_snn(spike_mode)
        self.head = layer.Linear(embed_dims, num_classes)

        self.apply(self._init_weights)

    def _init_weights(self, m):
        if isinstance(m, SparseLayer.SpConv3d):
            trunc_normal_(m.weight, std=0.02)
            if m.bias is not None:
                nn.init.constant_(m.bias, 0)
        elif isinstance(m, spconv.SubMConv3d):
            trunc_normal_(m.weight, std=0.02)
            if m.bias is not None:
                nn.init.constant_(m.bias, 0)
        elif isinstance(m, SparseLayer.SpBatchNorm):
            nn.init.constant_(m.bias, 0)
            nn.init.constant_(m.weight, 1.0)

    def voxel_to_spare(self, voxel_grid):
        # 1. 获取 batch_size 和空间形状
        sp_tensor_t = []
        if self.head_sn.step_mode == 's':
            batch_size = voxel_grid.shape[0]
            channels = voxel_grid.shape[1]
            spatial_shape = list(voxel_grid.shape[2:])  # [32, 32, 32]

            # 2. 获取非零体素的索引
            # 使用 torch.nonzero 获取非零体素的索引
            non_zero_indices = torch.nonzero(voxel_grid.sum(dim=1), as_tuple=False).contiguous()  # 形状为 [num_non_zero_voxels, 3]

            # 3. 创建特征张量
            features = voxel_grid[non_zero_indices[:, 0], :, non_zero_indices[:, 1], non_zero_indices[:, 2], non_zero_indices[:, 3]].contiguous()  # 形状为 [num_non_zero_voxels, 1]

            # 4. 创建 SparseTensor
            sp_tensor = spconv.SparseConvTensor(
                features=features,
                indices=non_zero_indices.int(),  # 这里的 indices 应为 [batch_idx, x, y, z] 的形式
                spatial_shape=spatial_shape,
                batch_size=batch_size
            )

            sp_tensor_t.append(sp_tensor)
        else:
            TT = voxel_grid.shape[0]
            batch_size = voxel_grid.shape[1]
            channels = voxel_grid.shape[2]
            spatial_shape = list(voxel_grid.shape[3:])
            for ii in range(TT):
                non_zero_indices = torch.nonzero(voxel_grid[ii].sum(dim=1), as_tuple=False).contiguous()  # 形状为 [num_non_zero_voxels, 3]
                features = voxel_grid[ii][non_zero_indices[:, 0], :, non_zero_indices[:, 1], non_zero_indices[:, 2], non_zero_indices[:, 3]].contiguous()  # 形状为 [num_non_zero_voxels, 1]
                sp_tensor = spconv.SparseConvTensor(
                    features=features,
                    indices=non_zero_indices.int(),  # 这里的 indices 应为 [batch_idx, x, y, z] 的形式
                    spatial_shape=spatial_shape,
                    batch_size=batch_size
                )
                sp_tensor_t.append(sp_tensor)

        return sp_tensor_t

    def forward(self, vox):
        sp_tensor_t = self.voxel_to_spare(vox) # [T B C W H D]
        sp_tensor_t = self.patch_embed(sp_tensor_t)
        TT = len(sp_tensor_t)
    
        # [2, 32, 256, 8, 8, 8]
        for blk in self.blocks:
            sp_tensor_t = blk(sp_tensor_t)

        sp_tensor_dense = [sp_tensor.dense() for sp_tensor in sp_tensor_t]
        sp_tensor_dense = torch.stack(sp_tensor_dense, dim=0)
        # [2, 32, 256, 8, 8, 8]
        sp_tensor_dense = sp_tensor_dense.flatten(-3).mean(-1)
        # [2, 32, 256]

        if TT == 1:
            sp_tensor_dense = sp_tensor_dense[0]

        sp_tensor_dense = self.head_sn(sp_tensor_dense)
        out = self.head(sp_tensor_dense)
        return out

@register_model
def vox_spikeformer_ms(pretrained=False, pretrained_cfg=None, **kwargs):

    model = VoxelTransformer(**kwargs)

    return model
