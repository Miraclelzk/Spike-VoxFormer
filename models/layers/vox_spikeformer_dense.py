import torch
import torch.nn as nn
import numpy as np
from timm.models.layers import DropPath
from timm.models.layers import trunc_normal_
from timm.models.registry import register_model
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
    

class SA_Conv(nn.Module):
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

        self.scale = 0.125
        self.q_conv = layer.Conv3d(dim, dim, kernel_size=1, stride=1, bias=False)
        self.q_bn = layer.BatchNorm3d(dim)
        self.q_sn = act_snn(spike_mode)

        self.k_conv = layer.Conv3d(dim, dim, kernel_size=1, stride=1, bias=False)
        self.k_bn = layer.BatchNorm3d(dim)
        self.k_sn = act_snn(spike_mode)

        self.v_conv = layer.Conv3d(dim, dim, kernel_size=1, stride=1, bias=False)
        self.v_bn = layer.BatchNorm3d(dim)
        self.v_sn = act_snn(spike_mode)

        self.talking_heads_sn = act_snn(spike_mode)

        self.proj_conv = layer.Conv3d(dim, dim, kernel_size=1, stride=1)
        self.proj_bn = layer.BatchNorm3d(dim)
        self.proj_sn = act_snn(spike_mode)



    def forward(self, x):
        if self.q_sn.step_mode == "s":
            B, C, H, W, D = x.shape
        else:
            T, B, C, H, W, D = x.shape

        N = H * W * D

        x_for_qkv = x
        q_conv_out = self.q_conv(x_for_qkv)
        q_conv_out = self.q_bn(q_conv_out)
        q_conv_out = self.q_sn(q_conv_out)

        k_conv_out = self.k_conv(x_for_qkv)
        k_conv_out = self.k_bn(k_conv_out)
        k_conv_out = self.k_sn(k_conv_out)

        v_conv_out = self.v_conv(x_for_qkv)
        v_conv_out = self.v_bn(v_conv_out)
        v_conv_out = self.v_sn(v_conv_out)

        if self.q_sn.step_mode == "s":
            q = (
                q_conv_out.flatten(-3)
                .transpose(-1, -2)
                .reshape(B, N, self.num_heads, C // self.num_heads)
                .permute(0, 2, 1, 3)
                .contiguous()
            )
            k = (
                k_conv_out.flatten(-3)
                .transpose(-1, -2)
                .reshape(B, N, self.num_heads, C // self.num_heads)
                .permute(0, 2, 1, 3)
                .contiguous()
            )
            v = (
                v_conv_out.flatten(-3)
                .transpose(-1, -2)
                .reshape(B, N, self.num_heads, C // self.num_heads)
                .permute(0, 2, 1, 3)
                .contiguous()
            )  # B head N C//h
        else:

            q = (
                q_conv_out.flatten(-3)
                .transpose(-1, -2)
                .reshape(T, B, N, self.num_heads, C // self.num_heads)
                .permute(0, 1, 3, 2, 4)
                .contiguous()
            )

            k = (
                k_conv_out.flatten(-3)
                .transpose(-1, -2)
                .reshape(T, B, N, self.num_heads, C // self.num_heads)
                .permute(0, 1, 3, 2, 4)
                .contiguous()
            )

            v = (
                v_conv_out.flatten(-3)
                .transpose(-1, -2)
                .reshape(T, B, N, self.num_heads, C // self.num_heads)
                .permute(0, 1, 3, 2, 4)
                .contiguous()
            )  # T B head N C//h
        
        kv = k.mul(v)
        kv = kv.sum(dim=-2, keepdim=True)
        kv = self.talking_heads_sn(kv)
        x = q.mul(kv)

        # 传统方式
        # attn = (q @ k.transpose(-2, -1)) * self.scale
        # attn_features = attn @ v

        if self.q_sn.step_mode == "s":
            x = x.transpose(-1, -2).reshape(B, C, H, W, D).contiguous()
        else:
            x = x.transpose(-1, -2).reshape(T, B, C, H, W, D).contiguous()
        # print("xxx2",x.shape)
        x = (self.proj_bn(self.proj_conv(x)))
        x = self.proj_sn(x)

        return x

class PatchEmbed(nn.Module):
    def __init__(
        self,
        in_channels=1,
        voxel_shape=[32,32,32],
        embed_dims=256,
        patch_size=8, 
        pooling_stat="1111",
        spike_mode="if"
    ):
        super().__init__()
        self.voxel_shape = voxel_shape
        self.pooling_stat = pooling_stat

        self.C = in_channels
        self.H, self.W, self.D = voxel_shape[0] // patch_size, voxel_shape[1] // patch_size, voxel_shape[2] // patch_size
        self.num_patches = self.H * self.W * self.D


        self.proj_conv = layer.Conv3d(
            in_channels, embed_dims // 8, kernel_size=3, stride=1, padding=1, bias=False
        )
        self.proj_bn = layer.BatchNorm3d(embed_dims // 8)
        self.proj_sn =  act_snn(spike_mode)
        self.maxpool = layer.MaxPool3d(kernel_size=3, stride=2, padding=1, dilation=1, ceil_mode=False)

        self.proj_conv1 = layer.Conv3d(
            embed_dims // 8,
            embed_dims // 4,
            kernel_size=3,
            stride=1,
            padding=1,
            bias=False,
        )
        self.proj_bn1 = layer.BatchNorm3d(embed_dims // 4)
        self.proj_sn1 =  act_snn(spike_mode)
        self.maxpool1 = layer.MaxPool3d(
            kernel_size=3, stride=2, padding=1, dilation=1, ceil_mode=False
        )

        self.proj_conv2 = layer.Conv3d(
            embed_dims // 4,
            embed_dims // 2,
            kernel_size=3,
            stride=1,
            padding=1,
            bias=False,
        )
        self.proj_bn2 = layer.BatchNorm3d(embed_dims // 2)
        self.proj_sn2 =  act_snn(spike_mode)
        self.maxpool2 = layer.MaxPool3d(
            kernel_size=3, stride=2, padding=1, dilation=1, ceil_mode=False
        )

        self.proj_conv3 = layer.Conv3d(embed_dims // 2, embed_dims, kernel_size=3, stride=1, padding=1, bias=False)
        self.proj_bn3 = layer.BatchNorm3d(embed_dims)
        self.proj_sn3 = act_snn(spike_mode)
        self.maxpool3 = layer.MaxPool3d(
            kernel_size=3, stride=2, padding=1, dilation=1, ceil_mode=False
        )

        self.rpe_conv = layer.Conv3d(embed_dims, embed_dims, kernel_size=3, stride=1, padding=1, bias=False)
        self.rpe_bn = layer.BatchNorm3d(embed_dims)
        self.rpe_sn = act_snn(spike_mode)
        

    def forward(self, x):
        # T, B, _, H, W = x.shape

        ############################################
        # × 3
        
        x = self.proj_conv(x)  # have some fire value
        x = self.proj_bn(x)
        x = self.proj_sn(x)

        x = self.proj_conv1(x)
        x = self.proj_bn1(x)
        x = self.proj_sn1(x)

        x = self.proj_conv2(x)
        x = self.proj_bn2(x)
        x = self.proj_sn2(x)
        x = self.maxpool2(x)

        # print("x1", x.shape)
        x = self.proj_conv3(x)
        x = self.proj_bn3(x)
        x = self.proj_sn3(x)
        x = self.maxpool3(x)

        ############################################
        x_feat = x
        
        x = self.rpe_conv(x)
        x = self.rpe_bn(x)
        x = self.rpe_sn(x)

        x = x + x_feat
        return x 

class MLP_Conv(nn.Module):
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
        self.fc1_conv = layer.Conv3d(in_features, hidden_features, kernel_size=1, stride=1)
        self.fc1_bn = layer.BatchNorm3d(hidden_features)
        self.fc1_sn = act_snn(spike_mode)

        self.fc2_conv = layer.Conv3d(hidden_features, out_features, kernel_size=1, stride=1)
        self.fc2_bn = layer.BatchNorm3d(out_features)
        self.fc2_sn = act_snn(spike_mode)

        self.c_hidden = hidden_features
        self.c_output = out_features

    def forward(self, x):

        x = self.fc1_conv(x)
        x = self.fc1_bn(x)
        x = self.fc1_sn(x)

        x = self.fc2_conv(x)
        x = self.fc2_bn(x)
        x = self.fc2_sn(x)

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
        self.attn = SA_Conv(
            dim,
            num_heads=num_heads,
            spike_mode=spike_mode
        )

        mlp_hidden_dim = int(dim * mlp_ratio)
        self.mlp = MLP_Conv(
            in_features=dim,
            hidden_features=mlp_hidden_dim,
            spike_mode=spike_mode

        )

    def forward(self, x):
        # VSA
        x_attn = self.attn(x)

        x = x + x_attn

        x_ = self.mlp(x)
        x = x + x_

        return x


class VoxelTransformer(nn.Module):
    # hannels   num_blocks   voxel_resolution
    def __init__(
            self, num_classes=40,
            voxel_shape=[32,32,32],
            embed_dims=256,
            num_heads=8,
            mlp_ratios=4,
            depths=2,
            spike_mode="if" ):
        super().__init__()

        in_channels = 1 
        patch_size = 8

        pooling_stat="1000"

        self.patch_embed = PatchEmbed(
            in_channels=in_channels,
            voxel_shape=voxel_shape,
            patch_size=patch_size, 
            embed_dims=embed_dims,
            pooling_stat=pooling_stat,
            spike_mode=spike_mode
        )

        self.blocks = nn.ModuleList(
            [
                Block_Conv(
                    dim=embed_dims,
                    num_heads=num_heads,
                    mlp_ratio=mlp_ratios,
                    spike_mode = spike_mode
                )
                for j in range(depths)
            ]
        )
        
        self.head_sn = act_snn(spike_mode)
        self.head = layer.Linear(embed_dims, num_classes)
        self.apply(self._init_weights)

    def _init_weights(self, m):
        if isinstance(m, layer.Conv3d):
            trunc_normal_(m.weight, std=0.02)
            if m.bias is not None:
                nn.init.constant_(m.bias, 0)
        elif isinstance(m, layer.BatchNorm3d):
            nn.init.constant_(m.bias, 0)
            nn.init.constant_(m.weight, 1.0)

    def forward(self, x):  

        x = self.patch_embed(x)
        
        for blk in self.blocks:
            x = blk(x)

        x = x.flatten(-3).mean(-1)
        x = self.head_sn(x)

        x = self.head(x)
        return x


@register_model
def vox_spikeformer_dense(pretrained=False, pretrained_cfg=None, **kwargs):

    model = VoxelTransformer(**kwargs)

    return model