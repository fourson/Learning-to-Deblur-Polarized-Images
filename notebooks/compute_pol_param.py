import os

import cv2
import numpy as np

prefix = '../results'
in_dir = prefix + '/I{}_pred'
out_DoP_dir = prefix + '/DoP_pred'
out_AoP_dir = prefix + '/AoP_pred'
out_S0_dir = prefix + '/S0_pred'


def ensure_dir(path):
    if not os.path.exists(path):
        os.makedirs(path)


ensure_dir(out_DoP_dir)
ensure_dir(out_AoP_dir)
ensure_dir(out_S0_dir)


def compute_Si_from_Ii(I1, I2, I3, I4):
    S0 = (I1 + I2 + I3 + I4) / 2  # I
    S1 = I3 - I1  # I*p*cos(2*theta)
    S2 = I4 - I2  # I*p*sin(2*theta)
    DoP = np.clip(np.sqrt(S1 ** 2 + S2 ** 2) / (S0 + 1e-7), a_min=0, a_max=1)  # in [0, 1]
    AoP = np.arctan2(S2, S1) / 2  # in [-pi/2, pi/2]
    AoP = (AoP < 0) * np.pi + AoP  # convert to [0, pi] by adding pi to negative values
    return S0, S1, S2, DoP, AoP


pol_img_dirs = [in_dir.format(i + 1) for i in range(4)]
for name in os.listdir(pol_img_dirs[0]):
    pol_imgs_path = [os.path.join(pol_img_dir, name) for pol_img_dir in pol_img_dirs]
    pol_imgs = [np.float32(cv2.cvtColor(cv2.imread(pol_img_path), cv2.COLOR_BGR2RGB)) / 255 for pol_img_path in
                pol_imgs_path]
    I1, I2, I3, I4 = pol_imgs
    S0, S1, S2, DoP, AoP = compute_Si_from_Ii(I1, I2, I3, I4)
    np.save(os.path.join(out_DoP_dir, name[:-4] + '.npy'), DoP)
    np.save(os.path.join(out_AoP_dir, name[:-4] + '.npy'), AoP)
    np.save(os.path.join(out_S0_dir, name[:-4] + '.npy'), S0)
