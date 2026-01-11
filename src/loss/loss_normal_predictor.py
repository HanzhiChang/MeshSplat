from dataclasses import dataclass

import torch
from jaxtyping import Float
from torch import Tensor
import torch.nn.functional as F
import numpy as np
from typing import Optional, Literal

from ..dataset.types import BatchedExample
from ..model.decoder.decoder import DecoderOutput
from ..model.types import Gaussians
from .loss import Loss

from einops import rearrange

@dataclass
class LossNormalPredictorCfg:
    weight: float

@dataclass
class LossNormalPredictorCfgWrapper:
    normal_predictor: LossNormalPredictorCfg

class LossNormalPredictor(Loss[LossNormalPredictorCfg, LossNormalPredictorCfgWrapper]):

    def __init__(self, cfg: LossNormalPredictorCfgWrapper) -> None:
        super().__init__(cfg)

    def forward(
        self,
        prediction: DecoderOutput,
        batch: BatchedExample,
        gaussians: Gaussians,
        global_step: int,
        pseudo_label: Optional[Tensor] = None,
        input_prediction: Optional[list] = None,
    ):
    # ) -> Float[Tensor, ""]:
        assert pseudo_label is not None
        assert input_prediction is not None
        normal_gt = rearrange(pseudo_label, "b v c h w -> (b v) c h w")
        normal_gt_mask = rearrange(batch["context"]["mask"], "b v c h w -> (b v) c h w")
        for i in range(len(input_prediction[0])):
            if input_prediction[0][i] is not None:
                input_prediction[0][i] = rearrange(
                    input_prediction[0][i], "b v ... -> (b v) ...")
            if input_prediction[1][i] is not None:
                input_prediction[1][i] = rearrange(
                    input_prediction[1][i], "b v ... -> (b v) ...")
            if input_prediction[2][i] is not None:
                input_prediction[2][i] = rearrange(
                    input_prediction[2][i], "b v ... -> (b v) ...")
        
        loss = self.forward_UG(input_prediction[1], input_prediction[2], normal_gt, normal_gt_mask.bool())
        return self.cfg.weight * loss


    def forward_UG(self, pred_list, coord_list, gt_norm, gt_norm_mask):
        loss = 0.0
        for (pred, coord) in zip(pred_list, coord_list):
            if coord is None:
                pred = F.interpolate(pred, size=[gt_norm.size(2), gt_norm.size(3)], mode='bilinear', align_corners=True)
                pred_norm, pred_kappa = pred[:, 0:3, :, :], pred[:, 3:, :, :]

                dot = torch.cosine_similarity(pred_norm, gt_norm, dim=1)

                valid_mask = gt_norm_mask[:, 0, :, :].float() \
                            * (dot.detach() < 0.999).float() \
                            * (dot.detach() > -0.999).float()
                valid_mask = valid_mask > 0.5

                dot = dot[valid_mask]
                kappa = pred_kappa[:, 0, :, :][valid_mask]

                loss_pixelwise = - torch.log(torch.square(kappa) + 1) \
                                    + kappa * torch.acos(dot) \
                                    + torch.log(1 + torch.exp(-kappa * np.pi))
                loss = loss + torch.mean(loss_pixelwise)

            else:
                # coord: B, 1, N, 2
                # pred: B, 4, N
                gt_norm_ = F.grid_sample(gt_norm, coord, mode='nearest', align_corners=True)  # (B, 3, 1, N)
                gt_norm_mask_ = F.grid_sample(gt_norm_mask.float(), coord, mode='nearest', align_corners=True)  # (B, 1, 1, N)
                gt_norm_ = gt_norm_[:, :, 0, :]  # (B, 3, N)
                gt_norm_mask_ = gt_norm_mask_[:, :, 0, :] > 0.5  # (B, 1, N)

                pred_norm, pred_kappa = pred[:, 0:3, :], pred[:, 3:, :]

                dot = torch.cosine_similarity(pred_norm, gt_norm_, dim=1)  # (B, N)

                valid_mask = gt_norm_mask_[:, 0, :].float() \
                                * (dot.detach() < 0.999).float() \
                                * (dot.detach() > -0.999).float()
                valid_mask = valid_mask > 0.5

                dot = dot[valid_mask]
                kappa = pred_kappa[:, 0, :][valid_mask]

                loss_pixelwise = - torch.log(torch.square(kappa) + 1) \
                                    + kappa * torch.acos(dot) \
                                    + torch.log(1 + torch.exp(-kappa * np.pi))
                loss = loss + torch.mean(loss_pixelwise)

        return loss