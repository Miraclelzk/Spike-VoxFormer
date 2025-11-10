from timm.models import convnext, swin_transformer
from timm.models.registry import register_model
from torchvision import models

from models.layers import vox_spikeformer_dense
from models.layers import vox_spikeformer_ms
from models.layers import vox_spikeformer_sub