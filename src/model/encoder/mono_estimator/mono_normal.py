from dataclasses import dataclass

import torch
import torch.nn as nn
from torch import Tensor

from jaxtyping import Float
from typing import Tuple

from ....omnidata.modules.midas.dpt_depth import DPTDepthModel
from einops import rearrange

class MonoNormalEstimator(nn.Module):

    def __init__(self) -> None:
        super().__init__()

        pretrained_weights_path = 'src/omnidata/pretrained_models/omnidata_dpt_normal_v2.ckpt'
        self.model = DPTDepthModel(backbone='vitb_rn50_384', num_channels=3) # DPT Hybrid
        checkpoint = torch.load(pretrained_weights_path)
        if 'state_dict' in checkpoint:
            state_dict = {}
            for k, v in checkpoint['state_dict'].items():
                state_dict[k[6:]] = v
        else:
            state_dict = checkpoint
        self.model.load_state_dict(state_dict)
        self.set_device = False
        # self.model.eval()

    def forward(
        self,
        imgs: Float[Tensor, "batch view 3 height width"],
    ) -> Float[Tensor, "batch view 3 height width"]:
    # ) -> Float[Tensor, ""]:
        b, v, c, h, w = imgs.shape
        image = rearrange(imgs, "b v c h w -> (b v) c h w")
        if not self.set_device:
            self.model.to(image.device)
            self.set_device = True
        with torch.no_grad():
            normal_pseudo_gt = self.model(image).clamp(min=0, max=1)
            normal_pseudo_gt = torch.nn.functional.normalize(normal_pseudo_gt * 2 - 1, dim=1)
        normal_pseudo_gt = rearrange(normal_pseudo_gt, "(b v) c h w -> b v c h w", b=b, v=v).clone().detach()
        return normal_pseudo_gt