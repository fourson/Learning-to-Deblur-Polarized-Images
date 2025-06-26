import torch
import torch.nn.functional as F

from utils.util import torch_laplacian
from .networks import CONV3_3_IN_VGG_19


def content_loss(Ii_pred, Ii_gt, **kwargs):
    prefix = kwargs.get('prefix', '')

    l1_loss_lambda = kwargs.get('l1_loss_lambda', 1)
    l1_loss = F.l1_loss(Ii_pred, Ii_gt) * l1_loss_lambda
    print('{} content_loss: l1_loss:'.format(prefix), l1_loss.item())

    l2_loss_lambda = kwargs.get('l2_loss_lambda', 1)
    l2_loss = F.mse_loss(Ii_pred, Ii_gt) * l2_loss_lambda
    print('{} content_loss: l2_loss:'.format(prefix), l2_loss.item())

    model = CONV3_3_IN_VGG_19
    S0_pred_feature_map = model(Ii_pred)
    S0_gt_feature_map = model(Ii_gt).detach()  # we do not need the gradient of it
    perceptual_loss_lambda = kwargs.get('perceptual_loss_lambda', 1)
    perceptual_loss = F.mse_loss(S0_pred_feature_map, S0_gt_feature_map) * perceptual_loss_lambda
    print('{} content_loss: perceptual_loss:'.format(prefix), perceptual_loss.item())

    gradient_loss_lambda = kwargs.get('gradient_loss_lambda', 1)
    gradient_loss = F.mse_loss(torch.abs(torch_laplacian(Ii_pred)),
                               torch.abs(torch_laplacian(Ii_gt))) * gradient_loss_lambda
    print('{} content_loss: gradient_loss:'.format(prefix), gradient_loss.item())

    return l1_loss + l2_loss + perceptual_loss + gradient_loss


def Stokes_loss(S0_pred_a, S0_pred_b, S0_gt, S1_pred, S1_gt, S2_pred, S2_gt, **kwargs):
    S0_loss_lambda = kwargs.get('S0_loss_lambda', 1)
    S0_loss = (F.mse_loss(S0_pred_a, S0_gt) + F.mse_loss(S0_pred_b, S0_gt)) * S0_loss_lambda
    print('Stokes_loss: S0_loss:', S0_loss.item())

    S12_loss_lambda = kwargs.get('S12_loss_lambda', 1)
    S1_loss = F.mse_loss(S1_pred, S1_gt) * S12_loss_lambda
    print('Stokes_loss: S1_loss:', S1_loss.item())
    S2_loss = F.mse_loss(S2_pred, S2_gt) * S12_loss_lambda
    print('Stokes_loss: S2_loss:', S2_loss.item())

    S12_relative_loss_lambda = kwargs.get('S12_relative_loss_lambda', 1)
    # +2 to prevent numerical errors
    S12_relative_loss = F.mse_loss((S2_pred + 2) / (S1_pred + 2), (S2_gt + 2) / (S1_gt + 2)) * S12_relative_loss_lambda
    print('Stokes_loss: S12_relative_loss:', S12_relative_loss.item())

    return S0_loss + S1_loss + S2_loss + S12_relative_loss


def loss2(I1_pred, I2_pred, I3_pred, I4_pred, I1_gt, I2_gt, I3_gt, I4_gt, **kwargs):
    cl1 = content_loss(I1_pred, I1_gt, prefix='I1', **kwargs)
    cl2 = content_loss(I2_pred, I2_gt, prefix='I2', **kwargs)
    cl3 = content_loss(I3_pred, I3_gt, prefix='I3', **kwargs)
    cl4 = content_loss(I4_pred, I4_gt, prefix='I4', **kwargs)
    cl_full = cl1 + cl2 + cl3 + cl4
    print('full content_loss:', cl_full.item())

    # all of the Stokes parameters are not normalized to [0, 1]
    # S0: [0, 2]
    # S1: [-1, 1]
    S0_pred_a = I1_pred + I3_pred
    S0_pred_b = I2_pred + I4_pred
    S0_gt = (I1_gt + I2_gt + I3_gt + I4_gt) / 2
    S1_pred = I3_pred - I1_pred
    S1_gt = I3_gt - I1_gt
    S2_pred = I4_pred - I2_pred
    S2_gt = I4_gt - I2_gt
    sl_full = Stokes_loss(S0_pred_a, S0_pred_b, S0_gt, S1_pred, S1_gt, S2_pred, S2_gt, **kwargs)
    print('full Stokes_loss:', sl_full.item())

    return cl_full + sl_full
