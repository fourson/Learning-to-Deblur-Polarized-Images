from base.base_model import BaseModel

from .model_subnetwork1 import DefaultModel as Subnetwork1
from .model_subnetwork2 import DefaultModel as Subnetwork2


class DefaultModel(BaseModel):
    def __init__(self, norm_type='instance', use_dropout=False):
        super(DefaultModel, self).__init__()

        self.Subnetwork1 = Subnetwork1(32, norm_type, use_dropout)
        self.Subnetwork2 = Subnetwork2(32, norm_type, use_dropout)

    def forward(self, S0_hat, S1_hat, S2_hat, B1, B2, B3, B4):
        guiding_S0 = self.Subnetwork1(S0_hat, S1_hat, S2_hat)
        I1, I2, I3, I4 = self.Subnetwork2(guiding_S0, B1, B2, B3, B4)
        return guiding_S0, I1, I2, I3, I4
