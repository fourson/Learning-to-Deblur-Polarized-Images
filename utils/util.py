import os

import torch
import torch.nn.functional as F
import numpy as np
import cv2
import math


# Laplacian = torch.tensor([[0, 1, 0], [1, -4, 1], [0, 1, 0]], dtype=torch.float32).cuda()


def ensure_dir(path):
    if not os.path.exists(path):
        os.makedirs(path)


def get_lr_lambda(lr_lambda_tag):
    if lr_lambda_tag == 'default':
        # keep the same
        return lambda epoch: 1
    else:
        raise NotImplementedError('lr_lambda_tag [%s] is not found' % lr_lambda_tag)


def visualize_flow_torch(flow_tensor):
    # flow_tensor: (N, 2, H, W)
    # 色调H：用角度度量，取值范围为0°～360°，从红色开始按逆时针方向计算，红色为0°，绿色为120°,蓝色为240°
    # 饱和度S：取值范围为0.0～1.0
    # 亮度V：取值范围为0.0(黑色)～1.0(白色)
    N, _, H, W = flow_tensor.shape
    visualize_tensor = torch.zeros((N, 3, H, W), dtype=torch.float32, requires_grad=False)  # (N, 3, H, W)
    for i in range(N):
        flow = flow_tensor[i].numpy().transpose((1, 2, 0))  # (H, W, 2)
        mag, ang = cv2.cartToPolar(flow[:, :, 0], flow[:, :, 1])
        hsv = np.zeros((H, W, 3), np.uint8)  # (H, W, 3)
        hsv[:, :, 0] = ang * 180 / np.pi / 2
        hsv[:, :, 1] = cv2.normalize(mag, None, 0, 255, cv2.NORM_MINMAX)
        hsv[:, :, 2] = 255
        rgb = np.float32(cv2.cvtColor(hsv, cv2.COLOR_HSV2RGB)) / 255  # (H, W, 3)
        visualize_tensor[i] = torch.from_numpy(rgb.transpose((2, 0, 1)))
    return visualize_tensor


@torch.jit.script
def convolve_with_kernel(img_tensor, kernel_tensor):
    # (N, C, H, W) image tensor and (h, w) kernel tensor -> (N, C, H, W) output tensor
    # kernel_tensor should be a buffer in the model to avoid runtime error when DataParallel
    # eg:
    # self.register_buffer('laplace_kernel',
    #                      torch.tensor([[0, 1, 0], [1, -4, 1], [0, 1, 0]], dtype=torch.float32, requires_grad=False),
    #                      persistent=False
    #                      )
    N, C, H, W = img_tensor.shape
    h, w = kernel_tensor.shape
    return F.conv2d(
        F.pad(img_tensor.reshape(N * C, 1, H, W),
              pad=[(h - 1) // 2, (h - 1) // 2, (w - 1) // 2, (w - 1) // 2],
              mode='reflect'
              ),
        kernel_tensor.reshape(1, 1, h, w)
    ).reshape(N, C, H, W)


@torch.jit.script
def torch_laplacian(img_tensor):
    # (N, C, H, W) image tensor -> (N, C, H, W) edge tensor, the same as cv2.Laplacian
    padded = F.pad(img_tensor, pad=[1, 1, 1, 1], mode='reflect')
    return padded[:, :, 2:, 1:-1] + padded[:, :, 0:-2, 1:-1] + padded[:, :, 1:-1, 2:] + padded[:, :, 1:-1, 0:-2] - \
           4 * img_tensor


@torch.jit.script
def convert_flows_to_angle_and_length(flows):
    # (N, 2*n_flow, H, W) flows -> (N, n_flow, H, W) angle and (N, n_flow, H, W) length
    u = flows[:, 0::2, :, :]
    v = flows[:, 1::2, :, :]
    angle = torch.atan2(-v, u)
    length = torch.sqrt(u ** 2 + v ** 2)
    return angle, length


@torch.jit.script
def compute_S0_DoP_AoP(I1, I2, I3, I4):
    S0 = (I1 + I2 + I3 + I4) / 2  # I
    S1 = I3 - I1  # I*p*cos(2*theta)
    S2 = I4 - I2  # I*p*sin(2*theta)
    DoP = torch.clamp(torch.sqrt(S1 ** 2 + S2 ** 2) / (S0 + 1e-7), min=0, max=1)  # in [0, 1]
    AoP = torch.atan2(S2, S1) / 2  # in [-pi/2, pi/2]
    AoP = (AoP < 0) * math.pi + AoP  # convert to [0, pi] by adding pi to negative values
    return S0 / 2, DoP, AoP / math.pi  # normalized to [0, 1]
