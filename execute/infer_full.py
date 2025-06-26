import os
import argparse
import importlib
import sys
import time

import torch
from tqdm import tqdm
import math
import cv2


@torch.jit.script
def compute_S0_DoP_AoP(I1, I2, I3, I4):
    S0 = (I1 + I2 + I3 + I4) / 2  # I
    S1 = I3 - I1  # I*p*cos(2*theta)
    S2 = I4 - I2  # I*p*sin(2*theta)
    DoP = torch.clamp(torch.sqrt(S1 ** 2 + S2 ** 2) / (S0 + 1e-7), min=0, max=1)  # in [0, 1]
    AoP = torch.atan2(S2, S1) / 2  # in [-pi/2, pi/2]
    AoP = (AoP < 0) * math.pi + AoP  # convert to [0, pi] by adding pi to negative values
    return S0 / 2, DoP, AoP / math.pi  # normalized to [0, 1]


def infer_default():
    I1_pred_dir = os.path.join(result_dir, 'I1_pred')
    I2_pred_dir = os.path.join(result_dir, 'I2_pred')
    I3_pred_dir = os.path.join(result_dir, 'I3_pred')
    I4_pred_dir = os.path.join(result_dir, 'I4_pred')
    util.ensure_dir(I1_pred_dir)
    util.ensure_dir(I2_pred_dir)
    util.ensure_dir(I3_pred_dir)
    util.ensure_dir(I4_pred_dir)

    time_all = 0

    with torch.no_grad():
        for batch_idx, sample in enumerate(tqdm(data_loader, ascii=True)):
            name = sample['name'][0]

            # get data and send them to GPU
            B1 = sample['B1'].to(device)
            B2 = sample['B2'].to(device)
            B3 = sample['B3'].to(device)
            B4 = sample['B4'].to(device)

            S0_hat, DoP_hat, AoP_hat = compute_S0_DoP_AoP(B1, B2, B3, B4)
            S1_hat, S2_hat = B1 - B3, B2 - B4
            S1_hat, S2_hat = (S1_hat + 1) / 2, (S2_hat + 1) / 2

            # get network output
            start_time = time.time()
            guiding_S0_pred, I1_pred, I2_pred, I3_pred, I4_pred = model(S0_hat, S1_hat, S2_hat, B1, B2, B3, B4)
            end_time = time.time()
            delta_time = end_time - start_time
            time_all += delta_time

            I1_pred_img = I1_pred.squeeze().cpu().numpy().transpose(1, 2, 0)
            I2_pred_img = I2_pred.squeeze().cpu().numpy().transpose(1, 2, 0)
            I3_pred_img = I3_pred.squeeze().cpu().numpy().transpose(1, 2, 0)
            I4_pred_img = I4_pred.squeeze().cpu().numpy().transpose(1, 2, 0)
            cv2.imwrite(os.path.join(I1_pred_dir, name + '.png'), cv2.cvtColor(I1_pred_img * 255, cv2.COLOR_RGB2BGR))
            cv2.imwrite(os.path.join(I2_pred_dir, name + '.png'), cv2.cvtColor(I2_pred_img * 255, cv2.COLOR_RGB2BGR))
            cv2.imwrite(os.path.join(I3_pred_dir, name + '.png'), cv2.cvtColor(I3_pred_img * 255, cv2.COLOR_RGB2BGR))
            cv2.imwrite(os.path.join(I4_pred_dir, name + '.png'), cv2.cvtColor(I4_pred_img * 255, cv2.COLOR_RGB2BGR))

    print(time_all)


if __name__ == '__main__':
    MODULE = 'full'
    parser = argparse.ArgumentParser()
    parser.add_argument('-r', '--resume', required=True, type=str, help='path to latest checkpoint')
    parser.add_argument('-d', '--device', default=None, type=str, help='indices of GPUs to enable (default: all)')
    parser.add_argument('--data_dir', required=True, type=str, help='dir of input data')
    parser.add_argument('--result_dir', required=True, type=str, help='dir to save result')
    parser.add_argument('--data_loader_type', default='InferDataLoader', type=str, help='which data loader to use')
    subparsers = parser.add_subparsers(help='which func to run', dest='func')

    # add subparsers and their args for each func
    subparser_default = subparsers.add_parser("default")

    args = parser.parse_args()

    if args.device:
        os.environ["CUDA_VISIBLE_DEVICES"] = args.device

    sys.path.append(os.path.dirname(os.path.dirname(__file__)))  # add project root to PATH
    from utils import util

    # load checkpoint
    checkpoint = torch.load(args.resume)
    config = checkpoint['config']
    assert config['module'] == MODULE

    # setup data_loader instances
    # we choose batch_size=1(default value)
    module_data = importlib.import_module('.data_loader_' + MODULE, package='data_loader')
    data_loader_class = getattr(module_data, args.data_loader_type)
    data_loader = data_loader_class(data_dir=args.data_dir)

    # build model architecture
    module_arch = importlib.import_module('.model_' + MODULE, package='model')
    model_class = getattr(module_arch, config['model']['type'])
    model = model_class(**config['model']['args'])

    # prepare model
    device = torch.device('cuda:0' if torch.cuda.is_available() else 'cpu')
    model = model.to(device)
    model.load_state_dict(checkpoint['model'])

    # set the model to validation mode
    model.eval()

    # ensure result_dir
    result_dir = args.result_dir
    util.ensure_dir(result_dir)

    # run the selected func
    if args.func == 'default':
        infer_default()
    else:
        # run the default
        infer_default()
