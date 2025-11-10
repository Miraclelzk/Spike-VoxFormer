import torch
import torch.nn as nn
import numpy as np
from timm.models.layers import trunc_normal_
from timm.models.registry import register_model

class SA_Conv(nn.Module):
    def __init__(
        self,
        dim,
        num_heads=8

    ):
        super().__init__()
        assert (
            dim % num_heads == 0
        ), f"dim {dim} should be divided by num_heads {num_heads}."
        self.dim = dim

        self.num_heads = num_heads

        self.scale = 0.125
        self.q_conv = nn.Conv3d(dim, dim, kernel_size=1, stride=1, bias=False)
        self.q_bn = nn.BatchNorm3d(dim)
        self.q_relu = nn.ReLU(inplace=True)

        self.k_conv = nn.Conv3d(dim, dim, kernel_size=1, stride=1, bias=False)
        self.k_bn = nn.BatchNorm3d(dim)
        self.k_relu = nn.ReLU(inplace=True)

        self.v_conv = nn.Conv3d(dim, dim, kernel_size=1, stride=1, bias=False)
        self.v_bn = nn.BatchNorm3d(dim)
        self.v_relu = nn.ReLU(inplace=True)

        self.attn_relu = nn.ReLU(inplace=True)

        self.softmax = nn.Softmax(dim=-1)

        self.proj_conv = nn.Conv3d(dim, dim, kernel_size=1, stride=1)
        self.proj_bn = nn.BatchNorm3d(dim)
        self.proj_relu = nn.ReLU(inplace=True)

        

    def forward(self, x):
        B, C, H, W, D = x.shape
        N = H * W * D

        x_for_qkv = x
        q_conv_out = self.q_conv(x_for_qkv)
        q_conv_out = self.q_bn(q_conv_out).reshape(B, C, H, W, D).contiguous()
        q_conv_out = self.q_relu(q_conv_out)

        q = (
            q_conv_out.flatten(2)
            .transpose(-1, -2)
            .reshape(B, N, self.num_heads, C // self.num_heads)
            .permute(0, 2, 1, 3)
            .contiguous()
        )
        # print("q",q.shape)

        k_conv_out = self.k_conv(x_for_qkv)
        k_conv_out = self.k_bn(k_conv_out).reshape(B, C, H, W, D).contiguous()
        k_conv_out = self.k_relu(k_conv_out)

        k = (
            k_conv_out.flatten(2)
            .transpose(-1, -2)
            .reshape(B, N, self.num_heads, C // self.num_heads)
            .permute(0, 2, 1, 3)
            .contiguous()
        )
        # print("k",k.shape)

        v_conv_out = self.v_conv(x_for_qkv)
        v_conv_out = self.v_bn(v_conv_out).reshape(B, C, H, W, D).contiguous()
        v_conv_out = self.v_relu(v_conv_out)

        v = (
            v_conv_out.flatten(2)
            .transpose(-1, -2)
            .reshape(B, N, self.num_heads, C // self.num_heads)
            .permute(0, 2, 1, 3)
            .contiguous()
        )  # B head N C//h
        # print("v",v.shape)

        q = q * self.scale
        attn = (q @ k.transpose(-2, -1))
        attn = self.softmax(attn)

        x = (attn @ v)

        x = x.transpose(-1, -2).reshape(B, C, H, W, D).contiguous()

        x = (
            self.proj_bn(self.proj_conv(x))
            .reshape(B, C, H, W, D)
            .contiguous()
        )
        
        x = self.proj_relu(x)

        return x

class PatchEmbed(nn.Module):
    def __init__(
        self,
        in_channels=1,
        voxel_shape=[32,32,32],
        embed_dims=256,
        patch_size=8, 
        pooling_stat="1111"
    ):
        super().__init__()
        self.voxel_shape = voxel_shape
        self.pooling_stat = pooling_stat

        self.C = in_channels
        self.H, self.W, self.D = voxel_shape[0] // patch_size, voxel_shape[1] // patch_size, voxel_shape[2] // patch_size
        self.num_patches = self.H * self.W * self.D

        self.proj_conv = nn.Conv3d(in_channels, embed_dims // 8, kernel_size=3, stride=1, padding=1, bias=False)
        self.proj_bn = nn.BatchNorm3d(embed_dims // 8)
        self.proj_relu =  nn.ReLU(inplace=True)


        # self.maxpool = nn.MaxPool3d(kernel_size=3, stride=2, padding=1, dilation=1, ceil_mode=False)

        self.proj_conv1 = nn.Conv3d(
            embed_dims // 8,
            embed_dims // 4,
            kernel_size=3,
            stride=1,
            padding=1,
            bias=False,
        )
        self.proj_bn1 = nn.BatchNorm3d(embed_dims // 4)
        self.proj_relu1 =  nn.ReLU(inplace=True)
        self.maxpool1 = nn.MaxPool3d(kernel_size=3, stride=2, padding=1, dilation=1, ceil_mode=False)

        self.proj_conv2 = nn.Conv3d(
            embed_dims // 4,
            embed_dims // 2,
            kernel_size=3,
            stride=1,
            padding=1,
            bias=False,
        )
        self.proj_bn2 = nn.BatchNorm3d(embed_dims // 2)
        self.proj_relu2 =  nn.ReLU(inplace=True)
        self.maxpool2 = nn.MaxPool3d(kernel_size=3, stride=2, padding=1, dilation=1, ceil_mode=False)

        self.proj_conv3 = nn.Conv3d(embed_dims // 2, embed_dims, kernel_size=3, stride=1, padding=1, bias=False)
        self.proj_bn3 = nn.BatchNorm3d(embed_dims)
        self.proj_relu3 =  nn.ReLU(inplace=True)
        self.maxpool3 = nn.MaxPool3d(kernel_size=3, stride=2, padding=1, dilation=1, ceil_mode=False)

        self.rpe_conv = nn.Conv3d(embed_dims, embed_dims, kernel_size=3, stride=1, padding=1, bias=False)
        self.rpe_bn = nn.BatchNorm3d(embed_dims)
        self.rpe_relu =  nn.ReLU(inplace=True)
        

    def forward(self, x):
        # T, B, _, H, W = x.shape

        ############################################
        # × 3
        
        x = self.proj_conv(x)  # have some fire value
        x = self.proj_bn(x)
        x = self.proj_relu(x)

        x = self.proj_conv1(x)
        x = self.proj_bn1(x)
        x = self.proj_relu1(x)

        x = self.proj_conv2(x)
        x = self.proj_bn2(x)
        x = self.proj_relu2(x)
        x = self.maxpool2(x)

        # print("x1", x.shape)
        x = self.proj_conv3(x)
        x = self.proj_bn3(x)
        x = self.proj_relu3(x)
        x = self.maxpool3(x)

        ############################################
        x_feat = x
        
        x = self.rpe_conv(x)
        x = self.rpe_bn(x)
        x = self.rpe_relu(x)

        x = x + x_feat
        return x 

class MLP_Conv(nn.Module):
    def __init__(
        self,
        in_features,
        hidden_features=None,
        out_features=None,
    ):
        super().__init__()
        out_features = out_features or in_features
        hidden_features = hidden_features or in_features
        self.res = in_features == hidden_features
        self.fc1_conv = nn.Conv3d(in_features, hidden_features, kernel_size=1, stride=1)
        self.fc1_bn = nn.BatchNorm3d(hidden_features)
        self.fc1_relu = nn.ReLU(inplace=True)

        self.fc2_conv = nn.Conv3d(hidden_features, out_features, kernel_size=1, stride=1)
        self.fc2_bn = nn.BatchNorm3d(out_features)
        self.fc2_relu = nn.ReLU(inplace=True)

        self.c_hidden = hidden_features
        self.c_output = out_features

    def forward(self, x):

        x = self.fc1_conv(x)
        x = self.fc1_bn(x)
        x = self.fc1_relu(x)

        x = self.fc2_conv(x)
        x = self.fc2_bn(x)
        x = self.fc2_relu(x)

        return x


class Block_Conv(nn.Module):
    def __init__(
        self,
        dim,
        num_heads,
        mlp_ratio=4.0,
    ):
        super().__init__()
        self.attn = SA_Conv(
            dim,
            num_heads=num_heads
        )

        mlp_hidden_dim = int(dim * mlp_ratio)
        self.mlp = MLP_Conv(
            in_features=dim,
            hidden_features=mlp_hidden_dim
        )

    def forward(self, x):
        # VSA
        x_attn = self.attn(x)

        x = x + x_attn

        x_ = self.mlp(x)
        x = x + x_

        return x


class VoxelTransformer(nn.Module):
    def __init__(
            self, num_classes=40,
            voxel_shape=[32,32,32],
            embed_dims=256,
            num_heads=8,
            mlp_ratios=4,
            depths=2 ):
        super().__init__()

        in_channels = 1 
        patch_size = 8

        pooling_stat="1000"

        self.patch_embed = PatchEmbed(
            in_channels=in_channels,
            voxel_shape=voxel_shape,
            patch_size=patch_size, 
            embed_dims=embed_dims,
            pooling_stat=pooling_stat
        )

        self.blocks = nn.ModuleList(
            [
                Block_Conv(
                    dim=embed_dims,
                    num_heads=num_heads,
                    mlp_ratio=mlp_ratios)
                for j in range(depths)
            ]
        )
        
        self.head_relu = nn.ReLU()
        self.head = nn.Linear(embed_dims , num_classes)

        self.apply(self._init_weights)

    def _init_weights(self, m):
        if isinstance(m, nn.Conv3d):
            trunc_normal_(m.weight, std=0.02)
            if m.bias is not None:
                nn.init.constant_(m.bias, 0)
        elif isinstance(m, nn.BatchNorm3d):
            nn.init.constant_(m.bias, 0)
            nn.init.constant_(m.weight, 1.0)


    def forward(self, x):  

        x = self.patch_embed(x)

        for blk in self.blocks:
            x = blk(x)

        x = x.flatten(2).mean(2)
        x = self.head_relu(x)

        x = self.head(x)
        return x


@register_model
def vox_spikeformer_ann(pretrained=False, pretrained_cfg=None, **kwargs):

    model = VoxelTransformer(**kwargs)

    return model