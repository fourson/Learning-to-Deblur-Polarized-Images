import os
import fnmatch

import numpy as np
import cv2
from torch.utils.data import Dataset


class TrainDataset(Dataset):
    """
        # all of them are normalized to [0, 1]

        as input:
        S0_hat: blurry S0, [0, 1], as float32
        S1_hat: blurry S1, [0, 1], as float32
        S2_hat: blurry S2, [0, 1], as float32

        as target:
        S0: sharp S0, [0, 1], as float32
    """

    def __init__(self, data_dir, transform=None):
        self.B1_dir = os.path.join(data_dir, 'B1')
        self.B2_dir = os.path.join(data_dir, 'B2')
        self.B3_dir = os.path.join(data_dir, 'B3')
        self.B4_dir = os.path.join(data_dir, 'B4')

        self.I1_dir = os.path.join(data_dir, 'I1')
        self.I2_dir = os.path.join(data_dir, 'I2')
        self.I3_dir = os.path.join(data_dir, 'I3')
        self.I4_dir = os.path.join(data_dir, 'I4')

        self.blur_names = [file_name[:-4] for file_name in fnmatch.filter(os.listdir(self.B1_dir), '*.png')]

        self.transform = transform

    def __len__(self):
        return len(self.blur_names)

    def __getitem__(self, index):
        name = self.blur_names[index]

        B1 = np.float32(cv2.cvtColor(cv2.imread(os.path.join(self.B1_dir, name + '.png'), -1), cv2.COLOR_BGR2RGB)) / 255
        B2 = np.float32(cv2.cvtColor(cv2.imread(os.path.join(self.B2_dir, name + '.png'), -1), cv2.COLOR_BGR2RGB)) / 255
        B3 = np.float32(cv2.cvtColor(cv2.imread(os.path.join(self.B3_dir, name + '.png'), -1), cv2.COLOR_BGR2RGB)) / 255
        B4 = np.float32(cv2.cvtColor(cv2.imread(os.path.join(self.B4_dir, name + '.png'), -1), cv2.COLOR_BGR2RGB)) / 255
        S0_hat = (B1 + B2 + B3 + B4) / 2
        S1_hat = B3 - B1
        S2_hat = B4 - B2
        # as input:
        # (H, W, 3)
        S0_hat = S0_hat / 2
        S1_hat = (S1_hat + 1) / 2
        S2_hat = (S2_hat + 1) / 2

        I1 = np.float32(
            cv2.cvtColor(cv2.imread(os.path.join(self.I1_dir, name[:-3] + '.png'), -1), cv2.COLOR_BGR2RGB)) / 255
        I2 = np.float32(
            cv2.cvtColor(cv2.imread(os.path.join(self.I2_dir, name[:-3] + '.png'), -1), cv2.COLOR_BGR2RGB)) / 255
        I3 = np.float32(
            cv2.cvtColor(cv2.imread(os.path.join(self.I3_dir, name[:-3] + '.png'), -1), cv2.COLOR_BGR2RGB)) / 255
        I4 = np.float32(
            cv2.cvtColor(cv2.imread(os.path.join(self.I4_dir, name[:-3] + '.png'), -1), cv2.COLOR_BGR2RGB)) / 255
        S0 = (I1 + I2 + I3 + I4) / 2
        # as target:
        # (H, W, 3)
        S0 = S0 / 2

        if self.transform:
            S0_hat = self.transform(S0_hat)
            S1_hat = self.transform(S1_hat)
            S2_hat = self.transform(S2_hat)

            S0 = self.transform(S0)

        return {'S0_hat': S0_hat, 'S1_hat': S1_hat, 'S2_hat': S2_hat, 'S0': S0, 'name': name}


class InferDataset(Dataset):
    """
        # all of them are normalized to [0, 1]

        as input:
        S0_hat: blurry S0, [0, 1], as float32
        S1_hat: blurry S1, [0, 1], as float32
        S2_hat: blurry S2, [0, 1], as float32
    """

    def __init__(self, data_dir, transform=None):
        self.B1_dir = os.path.join(data_dir, 'B1')
        self.B2_dir = os.path.join(data_dir, 'B2')
        self.B3_dir = os.path.join(data_dir, 'B3')
        self.B4_dir = os.path.join(data_dir, 'B4')

        self.names = [file_name[:-4] for file_name in fnmatch.filter(os.listdir(self.B1_dir), '*.png')]

        self.transform = transform

    def __len__(self):
        return len(self.names)

    def __getitem__(self, index):
        name = self.names[index]

        B1 = np.float32(cv2.cvtColor(cv2.imread(os.path.join(self.B1_dir, name + '.png'), -1), cv2.COLOR_BGR2RGB)) / 255
        B2 = np.float32(cv2.cvtColor(cv2.imread(os.path.join(self.B2_dir, name + '.png'), -1), cv2.COLOR_BGR2RGB)) / 255
        B3 = np.float32(cv2.cvtColor(cv2.imread(os.path.join(self.B3_dir, name + '.png'), -1), cv2.COLOR_BGR2RGB)) / 255
        B4 = np.float32(cv2.cvtColor(cv2.imread(os.path.join(self.B4_dir, name + '.png'), -1), cv2.COLOR_BGR2RGB)) / 255
        S0_hat = (B1 + B2 + B3 + B4) / 2
        S1_hat = B3 - B1
        S2_hat = B4 - B2
        # as input:
        # (H, W, 3)
        S0_hat = S0_hat / 2
        S1_hat = (S1_hat + 1) / 2
        S2_hat = (S2_hat + 1) / 2

        if self.transform:
            S0_hat = self.transform(S0_hat)
            S1_hat = self.transform(S1_hat)
            S2_hat = self.transform(S2_hat)

        return {'S0_hat': S0_hat, 'S1_hat': S1_hat, 'S2_hat': S2_hat, 'name': name}
