from .loss_utils.total_variation_loss import TVLoss

from .loss_subnetwork1 import loss1
from .loss_subnetwork2 import loss2

tv = TVLoss()


def loss_full(guiding_S0_pred, S0_gt, I1_pred, I2_pred, I3_pred, I4_pred, I1_gt, I2_gt, I3_gt, I4_gt, **kwargs):
    Lc_lambda = kwargs.get('Lc_lambda', 1)
    Lc = loss1(guiding_S0_pred, S0_gt, **kwargs['Lc']) * Lc_lambda
    print('Lc:', Lc.item())

    Lp_lambda = kwargs.get('Lp_lambda', 1)
    Lp = loss2(I1_pred, I2_pred, I3_pred, I4_pred, I1_gt, I2_gt, I3_gt, I4_gt, **kwargs['Lp']) * Lp_lambda
    print('Lp:', Lp.item())

    return Lc + Lp
