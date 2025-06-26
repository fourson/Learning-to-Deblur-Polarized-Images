import torch
import torch.nn.functional as F

from utils.util import torch_laplacian
from .networks import CONV3_3_IN_VGG_19


def loss1(S0_pred, S0_gt, **kwargs):
    l1_loss_lambda = kwargs.get('l1_loss_lambda', 1)
    l1_loss = F.l1_loss(S0_pred, S0_gt) * l1_loss_lambda
    print('loss1: l1_loss:', l1_loss.item())

    l2_loss_lambda = kwargs.get('l2_loss_lambda', 1)
    l2_loss = F.mse_loss(S0_pred, S0_gt) * l2_loss_lambda
    print('loss1: l2_loss:', l2_loss.item())

    model = CONV3_3_IN_VGG_19
    S0_pred_feature_map = model(S0_pred)
    S0_gt_feature_map = model(S0_gt).detach()  # we do not need the gradient of it
    perceptual_loss_lambda = kwargs.get('perceptual_loss_lambda', 1)
    perceptual_loss = F.mse_loss(S0_pred_feature_map, S0_gt_feature_map) * perceptual_loss_lambda
    print('loss1: perceptual_loss:', perceptual_loss.item())

    gradient_loss_lambda = kwargs.get('gradient_loss_lambda', 1)
    gradient_loss = F.mse_loss(torch.abs(torch_laplacian(S0_pred)),
                               torch.abs(torch_laplacian(S0_gt))) * gradient_loss_lambda
    print('loss1: gradient_loss:', gradient_loss.item())

    return l1_loss + l2_loss + perceptual_loss + gradient_loss
