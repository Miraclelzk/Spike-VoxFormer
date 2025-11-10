import torch
import torch.nn as nn
import numpy as np
import spconv.pytorch as spconv
from spconv.pytorch.conv import SparseConvolution
from spikingjelly.activation_based import neuron, functional, surrogate, layer, base
from typing import List, Optional, Tuple, Union
from models.layers.NIIFNode import NIIFNode

class SpConv3d(spconv.SparseConv3d, base.StepModule):

    def __init__(self,
                in_channels,
                out_channels,
                kernel_size,
                stride=1,
                padding=0,
                bias= True,
                step_mode='s')-> None:
        super().__init__(in_channels = in_channels,
                            out_channels = out_channels,
                            kernel_size = kernel_size,
                            stride = stride,
                            padding = padding,
                            bias = bias)
        self.step_mode = step_mode

    def extra_repr(self):
        return super().extra_repr() + f', step_mode={self.step_mode}'
    
    def forward(self, x: List[spconv.SparseConvTensor])-> List[spconv.SparseConvTensor]:
        if self.step_mode == 's':
            x = [super(spconv.SparseConv3d, self).forward(x[0])]

        elif self.step_mode == 'm':
            if len(x) == 1:
                raise ValueError(f'expected x with shape [T], but got T = 1!') 
            x = [super(spconv.SparseConv3d, self).forward(tensor) for tensor in x]
        
        return x
    
class SpSubMConv3d(spconv.SubMConv3d, base.StepModule):

    def __init__(self,
                in_channels,
                out_channels,
                kernel_size,
                stride=1,
                padding=0,
                bias= True,
                step_mode='s')-> None:
        super().__init__(in_channels = in_channels,
                            out_channels = out_channels,
                            kernel_size = kernel_size,
                            stride = stride,
                            padding = padding,
                            bias = bias)
        self.step_mode = step_mode

    def extra_repr(self):
        return super().extra_repr() + f', step_mode={self.step_mode}'
    
    def forward(self, x: List[spconv.SparseConvTensor])-> List[spconv.SparseConvTensor]:
        if self.step_mode == 's':
            x = [super(spconv.SubMConv3d, self).forward(x[0])]

        elif self.step_mode == 'm':
            if len(x) == 1:
                raise ValueError(f'expected x with shape [T], but got T = 1!') 
            x = [super(spconv.SubMConv3d, self).forward(tensor) for tensor in x]
        
        return x
    
class SpMaxPool3d(spconv.SparseMaxPool3d, base.StepModule):

    def __init__(self,
                kernel_size,
                stride=None,
                padding=0,
                dilation=1,
                step_mode='s')-> None:
        super().__init__(kernel_size=kernel_size,
                        stride=stride,
                        padding=padding,
                        dilation=dilation)
        self.step_mode = step_mode

    def extra_repr(self):
        return super().extra_repr() + f', step_mode={self.step_mode}'
    
    def forward(self, x: List[spconv.SparseConvTensor])-> List[spconv.SparseConvTensor]:
        if self.step_mode == 's':
            x = [super(spconv.SparseMaxPool3d, self).forward(x[0])]

        elif self.step_mode == 'm':
            if len(x) == 1:
                raise ValueError(f'expected x with shape [T], but got T = 1!') 
            x = [super(spconv.SparseMaxPool3d, self).forward(tensor) for tensor in x]
        
        return x
    
class SpAvgPool3d(spconv.SparseAvgPool3d, base.StepModule):

    def __init__(self,
                kernel_size,
                stride=None,
                padding=0,
                dilation=1,
                step_mode='s')-> None:
        super().__init__(kernel_size = kernel_size,
                            stride = stride,
                            padding = padding,
                            dilation = dilation)
        self.step_mode = step_mode

    def extra_repr(self):
        return super().extra_repr() + f', step_mode={self.step_mode}'
    
    def forward(self, x: List[spconv.SparseConvTensor])-> List[spconv.SparseConvTensor]:
        if self.step_mode == 's':
            x = [super(spconv.SparseAvgPool3d, self).forward(x[0])]

        elif self.step_mode == 'm':
            if len(x) == 1:
                raise ValueError(f'expected x with shape [T], but got T = 1!') 
            x = [super(spconv.SparseAvgPool3d, self).forward(tensor) for tensor in x]
        
        return x

class SpBatchNorm(nn.BatchNorm1d, base.StepModule):

    def __init__(self,
                num_features,
                step_mode='s'):
        super().__init__(num_features = num_features)
        self.step_mode = step_mode

    def extra_repr(self):
        return super().extra_repr() + f', step_mode={self.step_mode}'
    
    def forward(self, x: List[spconv.SparseConvTensor])-> List[spconv.SparseConvTensor]:
        if self.step_mode == 's':
            x = [x[0].replace_feature(super(nn.BatchNorm1d,self).forward(x[0].features))]
        elif self.step_mode == 'm':
            if len(x) == 1:
                raise ValueError(f'expected x with shape [T], but got T = 1!') 
            x = [tensor.replace_feature(super(nn.BatchNorm1d,self).forward(tensor.features)) for tensor in x]
        return x
    


class SpNode(nn.Module):

    def __init__(self,
                spike_mode='if'):
        super().__init__()

        spike_mode = spike_mode.lower()
        if spike_mode == 'if':
            self.layer = neuron.IFNode(surrogate_function=surrogate.ATan(), detach_reset=True)
        elif spike_mode == 'lif':
            self.layer = neuron.LIFNode(surrogate_function=surrogate.ATan(), detach_reset=True)
        elif spike_mode == 'klif':
            self.layer = neuron.KLIFNode(surrogate_function=surrogate.ATan(), detach_reset=True)
        elif spike_mode == 'qif':
            self.layer = neuron.QIFNode(surrogate_function=surrogate.ATan(), detach_reset=True)
        elif spike_mode == 'niif':
            self.layer = NIIFNode(surrogate_function=surrogate.ATan(),mu=0.0,sigma=0.2, detach_reset=True)
        else:
            raise NotImplementedError('activation layer [%s] is not found' % spike_mode)

    def extra_repr(self):
        return self.layer.extra_repr()
    
    def forward(self, x: List[spconv.SparseConvTensor])-> List[spconv.SparseConvTensor]:
        T = len(x)
        features_list = [tensor.features for tensor in x]

        features_stacked = torch.stack(features_list, dim=0)  # shape [T, N, C]
        # print("features_stacked1",features_stacked.shape)
        # print(features_stacked)


        features_transformed = self.layer(features_stacked)
        # print("features_stacked2",features_stacked.shape)
        # print("features_stacked2 1",features_stacked[0].shape)
        # print("features_stacked2 2",features_stacked[1].shape)
        # print("features_stacked2 3",features_stacked[2].shape)
        # print("features_stacked2 4",features_stacked[3].shape)

        for i in range(len(x)):
            x[i].replace_feature(features_transformed[i])
        
        return x
        
def sp_add(*tens: List[spconv.SparseConvTensor])-> List[spconv.SparseConvTensor]:
    T1 = len(tens[0])
    T2 = len(tens[1])

    if T1 != T2:
        raise ValueError(f'T1 != T2') 
    res = [spconv.functional.sparse_add(t1, t2) for t1, t2 in zip(tens[0], tens[1])]

    return res 

    