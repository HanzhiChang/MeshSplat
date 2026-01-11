from .loss import Loss
from .loss_lpips import LossLpips, LossLpipsCfgWrapper
from .loss_mse import LossMse, LossMseCfgWrapper
from .loss_normal_predictor import LossNormalPredictor, LossNormalPredictorCfgWrapper
from .loss_chamfer_distance import LossChamferDistance, LossChamferDistanceCfgWrapper
from typing import Union

LOSSES = {
    LossLpipsCfgWrapper: LossLpips,
    LossMseCfgWrapper: LossMse,
    LossNormalPredictorCfgWrapper: LossNormalPredictor,
    LossChamferDistanceCfgWrapper: LossChamferDistance
}

LossCfgWrapper = Union[
    LossLpipsCfgWrapper, 
    LossMseCfgWrapper, 
    LossNormalPredictorCfgWrapper,
    LossChamferDistanceCfgWrapper
]


def get_losses(cfgs: list[LossCfgWrapper]) -> list[Loss]:
    return [LOSSES[type(cfg)](cfg) for cfg in cfgs]
