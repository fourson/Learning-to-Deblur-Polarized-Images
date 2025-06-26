import functools

import torch
import torch.nn as nn

from base.base_model import BaseModel

from .networks import get_norm_layer, ResBlock, DenseBlock


class DefaultModel(BaseModel):
    def __init__(self, init_dim=32, norm_type='instance', use_dropout=False):
        super(DefaultModel, self).__init__()

        norm_layer = get_norm_layer(norm_type)
        if type(norm_layer) == functools.partial:  # no need to use bias as BatchNorm2d has affine parameters
            use_bias = norm_layer.func != nn.BatchNorm2d
        else:
            use_bias = norm_layer != nn.BatchNorm2d

        # for guiding_S0
        self.feature_extraction_S0 = nn.Sequential(
            nn.Conv2d(3, init_dim, kernel_size=7, stride=1, padding=3, bias=use_bias),
            ResBlock(init_dim, norm_layer, use_dropout, use_bias),
            DenseBlock(in_channel=init_dim, growth_rate=16, n_blocks=3)
        )
        self.S0_feature_downsampling1 = nn.Sequential(
            nn.Conv2d(init_dim, init_dim * 2, kernel_size=4, stride=2, padding=1, bias=use_bias),
            norm_layer(init_dim * 2),
            nn.ReLU(inplace=True),
            ResBlock(init_dim * 2, norm_layer, use_dropout, use_bias),
        )
        self.S0_feature_downsampling2 = nn.Sequential(
            nn.Conv2d(init_dim * 2, init_dim * 4, kernel_size=4, stride=2, padding=1, bias=use_bias),
            norm_layer(init_dim * 4),
            nn.ReLU(inplace=True),
            ResBlock(init_dim * 4, norm_layer, use_dropout, use_bias),
        )

        # for B13 or B24
        self.feature_extraction_Bij = nn.Sequential(
            nn.Conv2d(6, init_dim, kernel_size=7, stride=1, padding=3, bias=use_bias),
            ResBlock(init_dim, norm_layer, use_dropout, use_bias)
        )
        self.Bij_feature_downsampling1 = nn.Sequential(
            nn.Conv2d(init_dim + init_dim, init_dim * 2, kernel_size=4, stride=2, padding=1, bias=use_bias),
            norm_layer(init_dim * 2),
            nn.ReLU(inplace=True),
            ResBlock(init_dim * 2, norm_layer, use_dropout, use_bias),
        )  # scale1 of multiscale context transferring encoder
        self.Bij_feature_downsampling2 = nn.Sequential(
            nn.Conv2d(init_dim * 2 + init_dim * 2, init_dim * 4, kernel_size=4, stride=2, padding=1, bias=use_bias),
            norm_layer(init_dim * 4),
            nn.ReLU(inplace=True),
            ResBlock(init_dim * 4, norm_layer, use_dropout, use_bias),
        )  # scale2 of multiscale context transferring encoder
        self.embed_block = nn.Sequential(
            nn.Conv2d(init_dim * 4 + init_dim * 4, init_dim * 4, kernel_size=1, stride=1, bias=use_bias),
            DenseBlock(in_channel=init_dim * 4, growth_rate=16, n_blocks=3)
        )
        self.Bij_feature_upsampling1 = nn.Sequential(
            nn.ConvTranspose2d(init_dim * 4 * 2, init_dim * 2, kernel_size=4, stride=2, padding=1, bias=use_bias),
            norm_layer(init_dim * 2),
            nn.ReLU(inplace=True),
            ResBlock(init_dim * 2, norm_layer, use_dropout, use_bias),
        )
        self.Bij_feature_upsampling2 = nn.Sequential(
            nn.ConvTranspose2d(init_dim * 2 * 2, init_dim, kernel_size=4, stride=2, padding=1, bias=use_bias),
            norm_layer(init_dim),
            nn.ReLU(inplace=True),
            ResBlock(init_dim, norm_layer, use_dropout, use_bias),
        )
        self.out = nn.Sequential(
            nn.Conv2d(init_dim, 6, kernel_size=1, stride=1, bias=use_bias),
            nn.Tanh()
        )

    def forward(self, guiding_S0, B1, B2, B3, B4):
        feature_S0_l = self.feature_extraction_S0(guiding_S0)
        feature_S0_m = self.S0_feature_downsampling1(feature_S0_l)
        feature_S0_s = self.S0_feature_downsampling2(feature_S0_m)

        # polarization-based grouping strategy: B13 & B24 instead of B1234
        B13 = torch.cat([B1, B3], dim=1)
        feature_B13_l = self.feature_extraction_Bij(B13)
        feature_B13_m = self.Bij_feature_downsampling1(torch.cat([feature_B13_l, feature_S0_l], dim=1))
        feature_B13_s = self.Bij_feature_downsampling2(torch.cat([feature_B13_m, feature_S0_m], dim=1))
        feature_B13_s_out = self.embed_block(torch.cat([feature_B13_s, feature_S0_s], dim=1))
        feature_B13_m_out = self.Bij_feature_upsampling1(torch.cat([feature_B13_s_out, feature_B13_s], dim=1))
        feature_B13_l_out = self.Bij_feature_upsampling2(torch.cat([feature_B13_m_out, feature_B13_m], dim=1))
        res13 = self.out(feature_B13_l_out)
        I13 = torch.clamp(res13 + B13, min=0, max=1)

        B24 = torch.cat([B2, B4], dim=1)
        feature_B24_l = self.feature_extraction_Bij(B24)
        feature_B24_m = self.Bij_feature_downsampling1(torch.cat([feature_B24_l, feature_S0_l], dim=1))
        feature_B24_s = self.Bij_feature_downsampling2(torch.cat([feature_B24_m, feature_S0_m], dim=1))
        feature_B24_s_out = self.embed_block(torch.cat([feature_B24_s, feature_S0_s], dim=1))
        feature_B24_m_out = self.Bij_feature_upsampling1(torch.cat([feature_B24_s_out, feature_B24_s], dim=1))
        feature_B24_l_out = self.Bij_feature_upsampling2(torch.cat([feature_B24_m_out, feature_B24_m], dim=1))
        res24 = self.out(feature_B24_l_out)
        I24 = torch.clamp(res24 + B24, min=0, max=1)

        I1, I3 = torch.split(I13, 3, dim=1)
        I2, I4 = torch.split(I24, 3, dim=1)
        return I1, I2, I3, I4
