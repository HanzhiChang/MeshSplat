from dataclasses import dataclass

import torch
from jaxtyping import Float
from torch import Tensor
from typing import Optional
from pytorch3d.loss import chamfer_distance

from ..dataset.types import BatchedExample
from ..model.decoder.decoder import DecoderOutput
from ..model.types import Gaussians
from .loss import Loss
from ..geometry.projection import transform_normal_world2cam

from einops import rearrange

@dataclass
class LossChamferDistanceCfg:
    weight: float
    alpha: float
    warmup: int
    max_steps: int
    confidence_clamp: float

@dataclass
class LossChamferDistanceCfgWrapper:
    chamfer_distance: LossChamferDistanceCfg


class LossChamferDistance(Loss[LossChamferDistanceCfg, LossChamferDistanceCfgWrapper]):

    def __init__(self, cfg: LossChamferDistanceCfgWrapper) -> None:
        super().__init__(cfg)

    def forward(
        self,
        prediction: DecoderOutput,
        batch: BatchedExample,
        gaussians: Gaussians,
        global_step: int,
        pseudo_label: Optional[Tensor] = None,
    ):
    # ) -> Float[Tensor, ""]:
        assert pseudo_label is not None
        b, v, n, c = pseudo_label.shape
        if c == 4:
            confidence_map = pseudo_label[..., 3]
            pseudo_label = pseudo_label[..., :3]
        cnt, loss = 0, 0
        for i in range(v):
            for j in range(i + 1, v):
                cd_loss, _ = chamfer_distance(
                    pseudo_label[:, i],
                    pseudo_label[:, j],
                    batch_reduction=None,
                    point_reduction=None,
                )
                
                cd_loss_final = cd_loss[0] * confidence_map[:, i] + cd_loss[1] * confidence_map[:, j]
                cd_loss = cd_loss_final.mean()

                cf_loss = -torch.log(torch.clamp_min(
                    confidence_map[:, i], self.cfg.confidence_clamp) + 1e-6)
                cf_loss += -torch.log(torch.clamp_min(
                    confidence_map[:, j], self.cfg.confidence_clamp) + 1e-6)
                cf_loss = cf_loss.mean()

                loss += cd_loss + self.cfg.alpha * cf_loss
                cnt += 1
                
        loss = loss / cnt

        weight = 0 + self.cfg.weight * min(
            max(global_step - self.cfg.warmup, 0) / (self.cfg.max_steps - self.cfg.warmup), 1)
        return loss * weight