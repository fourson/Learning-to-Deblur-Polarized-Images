import os
import fnmatch

import numpy as np
import cv2
from torch.utils.data import Dataset


class TrainAndInferDataset(Dataset):
    """
        # we put InferDataset into this since in the training process we use GT S0 as the guiding signal

        as input:
        B_{1,2,3,4}: blurry image, [0, 1], as float32

        as target:
        I_{1,2,3,4}: sharp image, [0, 1], as float32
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

        # as input:
        # (H, W, 3)
        B1 = cv2.cvtColor(cv2.imread(os.path.join(self.B1_dir, name + '.png'), -1), cv2.COLOR_BGR2RGB)
        B2 = cv2.cvtColor(cv2.imread(os.path.join(self.B2_dir, name + '.png'), -1), cv2.COLOR_BGR2RGB)
        B3 = cv2.cvtColor(cv2.imread(os.path.join(self.B3_dir, name + '.png'), -1), cv2.COLOR_BGR2RGB)
        B4 = cv2.cvtColor(cv2.imread(os.path.join(self.B4_dir, name + '.png'), -1), cv2.COLOR_BGR2RGB)

        # as target:
        # (H, W, 3)
        I1 = cv2.cvtColor(cv2.imread(os.path.join(self.I1_dir, name[:-3] + '.png'), -1), cv2.COLOR_BGR2RGB)
        I2 = cv2.cvtColor(cv2.imread(os.path.join(self.I2_dir, name[:-3] + '.png'), -1), cv2.COLOR_BGR2RGB)
        I3 = cv2.cvtColor(cv2.imread(os.path.join(self.I3_dir, name[:-3] + '.png'), -1), cv2.COLOR_BGR2RGB)
        I4 = cv2.cvtColor(cv2.imread(os.path.join(self.I4_dir, name[:-3] + '.png'), -1), cv2.COLOR_BGR2RGB)

        if self.transform:
            B1 = self.transform(B1)
            B2 = self.transform(B2)
            B3 = self.transform(B3)
            B4 = self.transform(B4)

            I1 = self.transform(I1)
            I2 = self.transform(I2)
            I3 = self.transform(I3)
            I4 = self.transform(I4)

        return {'B1': B1, 'B2': B2, 'B3': B3, 'B4': B4, 'I1': I1, 'I2': I2, 'I3': I3, 'I4': I4, 'name': name}


class InferSingleStageDataset(Dataset):
    """
        as input:
        B_{1,2,3,4}: blurry image, [0, 1], as float32
        S0: guiding S0 (estimated from stage1), [0, 1], as float32
    """

    def __init__(self, data_dir, transform=None):
        self.B1_dir = os.path.join(data_dir, 'B1')
        self.B2_dir = os.path.join(data_dir, 'B2')
        self.B3_dir = os.path.join(data_dir, 'B3')
        self.B4_dir = os.path.join(data_dir, 'B4')
        self.guiding_S0_dir = os.path.join(data_dir, 'guiding_S0')

        self.names = [file_name[:-4] for file_name in fnmatch.filter(os.listdir(self.B1_dir), '*.png')]

        self.transform = transform

    def __len__(self):
        return len(self.names)

    def __getitem__(self, index):
        name = self.names[index]

        # as input:
        # (H, W, 3)
        B1 = cv2.cvtColor(cv2.imread(os.path.join(self.B1_dir, name + '.png'), -1), cv2.COLOR_BGR2RGB)
        B2 = cv2.cvtColor(cv2.imread(os.path.join(self.B2_dir, name + '.png'), -1), cv2.COLOR_BGR2RGB)
        B3 = cv2.cvtColor(cv2.imread(os.path.join(self.B3_dir, name + '.png'), -1), cv2.COLOR_BGR2RGB)
        B4 = cv2.cvtColor(cv2.imread(os.path.join(self.B4_dir, name + '.png'), -1), cv2.COLOR_BGR2RGB)
        guiding_S0 = np.load(os.path.join(self.guiding_S0_dir, name + '.npy'))

        if self.transform:
            B1 = self.transform(B1)
            B2 = self.transform(B2)
            B3 = self.transform(B3)
            B4 = self.transform(B4)
            guiding_S0 = self.transform(guiding_S0)

        return {'B1': B1, 'B2': B2, 'B3': B3, 'B4': B4, 'guiding_S0': guiding_S0, 'name': name}
