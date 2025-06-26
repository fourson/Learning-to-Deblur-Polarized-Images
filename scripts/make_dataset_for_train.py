import os
import fnmatch

import numpy as np
import cv2

from scripts.script_utils.CameraMotion import TrajectoryGenerator, PatchWiseTrajectoryGenerator, \
    blur_image_by_patch_wise_trajectory
from scripts.script_utils.Noise import Noise


def ensure_dir(path):
    if not os.path.exists(path):
        os.makedirs(path)


def ensure_dirs(base_dir, dir_names):
    for dir_name in dir_names:
        ensure_dir(os.path.join(base_dir, dir_name))


def read_img(path, rgb=True):
    img = cv2.imread(path, -1)
    if rgb:
        img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
    img = np.float32(img) / 255.
    return img


def write_img(path, img, rgb=True):
    if rgb:
        img = cv2.cvtColor(img, cv2.COLOR_RGB2BGR)
    img = img * 255
    cv2.imwrite(path, img)


def resize_and_crop(I_list, mode):
    if mode == '':
        return I_list

    if mode == 'resize':
        # directly resize to 256 * 256
        func = lambda x: x[0::2, 0::2, :]
    elif mode == 'mid':
        # crop in the middle to 256 * 256
        func = lambda x: x[128:384, 128:384, :]
    else:
        raise Exception('??????????')

    return [func(I) for I in I_list]


def flip(I_list, mode):
    if mode == 'noflip':
        return I_list

    if mode == 'flip':
        func = lambda x: np.flip(x, axis=(0, 1))
    else:
        raise Exception('??????????')

    return [func(I) for I in I_list]


class Maker:
    """
        output for train: I1, I2, I3, I4, B1, B2, B3, B4
        * all images are in [0, 1+]
        * images are in [R, G, B] manner
    """

    def __init__(self, base_dir, out_base_dir, base_trajectory_args, patch_wise_trajectory_args, trajectory_num=5,
                 patch_size=16):
        self.base_dir = base_dir
        self.out_base_dir = out_base_dir

        self.base_trajectory_args = base_trajectory_args
        self.patch_wise_trajectory_args = patch_wise_trajectory_args
        self.trajectory_num = trajectory_num
        self.patch_size = patch_size

        self.names = [file_name[:-4] for file_name in
                      sorted(fnmatch.filter(os.listdir(os.path.join(self.base_dir, 'I1')), '*.png'))]
        print('Pre-processing the following files: {}'.format(self.names))

        self.resize_and_crop_modes = ['resize', 'mid']
        self.flip_modes = ['noflip', 'flip']

    def _generate_random_trajectory(self):
        trajectory_fail_cnt = 0
        while (base_trajectory := TrajectoryGenerator(**self.base_trajectory_args).generate()) is None:
            print('Sanity check fail, regenerate a trajectory')
            trajectory_fail_cnt += 1
        if trajectory_fail_cnt > 0:
            print('A trajectory is successfully generated after failing {} times.'.format(trajectory_fail_cnt))

        patch_wise_trajectory_fail_cnt = 0
        while (
                patch_wise_trajectory := PatchWiseTrajectoryGenerator(base_trajectory,
                                                                      **self.patch_wise_trajectory_args).generate()
        ) is None:
            print('Sanity check fail, regenerate a patch_wise_trajectory')
            patch_wise_trajectory_fail_cnt += 1
        if patch_wise_trajectory_fail_cnt > 0:
            print('A patch_wise_trajectory is successfully generated after failing {} times.'.format(
                patch_wise_trajectory_fail_cnt))
        return base_trajectory, patch_wise_trajectory

    def __len__(self):
        return len(self.names) * len(self.resize_and_crop_modes) * len(self.flip_modes) * self.trajectory_num

    def make(self):
        cnt = 1
        for name in self.names:
            print('Fetching {}'.format(name))
            path_str = os.path.join(self.base_dir, 'I{}', name + '.png')
            # all images should be resized to 512 * 512 first
            I_list = [read_img(path_str.format(i))[0::2, 0::2, :] for i in range(1, 5)]
            for mode in self.resize_and_crop_modes:
                print('resize_and_crop: {}'.format(mode))
                name1 = '{}_{}'.format(name, mode)
                I_list1 = resize_and_crop(I_list, mode)

                for mode in self.flip_modes:
                    print('flip: {}'.format(mode))
                    name2 = '{}_{}'.format(name1, mode)
                    I_list2 = flip(I_list1, mode)

                    save_gt_flag = True
                    for i in range(self.trajectory_num):
                        print('Generating {}-th trajectory'.format(i))
                        base_trajectory, patch_wise_trajectory = self._generate_random_trajectory()

                        B_list = [
                            Noise().add_noise(
                                blur_image_by_patch_wise_trajectory(
                                    I, patch_wise_trajectory, self.patch_size
                                ),
                                rgb=True
                            )
                            for I in I_list2
                        ]

                        if save_gt_flag:
                            # save gt only for the first kernel to save space
                            data_item = {
                                'I1': I_list2[0],
                                'I2': I_list2[1],
                                'I3': I_list2[2],
                                'I4': I_list2[3],
                                'B1': B_list[0],
                                'B2': B_list[1],
                                'B3': B_list[2],
                                'B4': B_list[3]
                            }
                            save_gt_flag = False
                        else:
                            data_item = {
                                'B1': B_list[0],
                                'B2': B_list[1],
                                'B3': B_list[2],
                                'B4': B_list[3]
                            }
                        name_ = '{}_{:0>2d}'.format(name2, i)

                        # write to files
                        for tag, data in data_item.items():
                            out_subdir = os.path.join(self.out_base_dir, tag)
                            ensure_dir(out_subdir)
                            if tag.startswith('I'):
                                print('Write gt: {}'.format(name2))
                                write_img(os.path.join(out_subdir, name2 + '.png'), data, rgb=True)
                            else:
                                print('Write blur: {}'.format(name_))
                                write_img(os.path.join(out_subdir, name_ + '.png'), data, rgb=True)
                        print('==========Finishing {}/{}=========='.format(cnt, len(self)))
                        cnt += 1


if __name__ == '__main__':
    maker_args = {
        'base_dir': '../DeblurPolSourceFiles/for_train',
        'out_base_dir': '../data/train',
        'base_trajectory_args': {
            'canvas': 16,
            'samples': 13,
            'arc_len': None,
            'central_angle': None,
            'position_angle': None,
            'clock_wise': None,
            'downsampling': 1,
        },
        'patch_wise_trajectory_args': {
            'canvas': 16,
            'patch_number': (16, 16),
            'z_center': None,
            'z_translation_size': None,
            'z_rotation_angle': None,
            'z_rotation_size': None,
            'downsampling': 1,
        },
        'trajectory_num': 5,  # 5 trajectory * 2 resize_and_crop_modes * 2 flip_modes = 20
        'patch_size': 16
    }

    maker = Maker(**maker_args)
    maker.make()
