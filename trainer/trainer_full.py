import numpy as np
import torch
from torchvision.utils import make_grid

from base.base_trainer import BaseTrainer
from utils.util import compute_S0_DoP_AoP


class DefaultTrainer(BaseTrainer):
    """
        Trainer class

        Note:
            Inherited from BaseTrainer.
        """

    def __init__(self, config, model, loss, metrics, optimizer, lr_scheduler, resume, data_loader,
                 valid_data_loader=None, train_logger=None, **extra_args):
        super(DefaultTrainer, self).__init__(config, model, loss, metrics, optimizer, lr_scheduler, resume,
                                             train_logger)

        self.data_loader = data_loader
        self.valid_data_loader = valid_data_loader
        self.do_validation = self.valid_data_loader is not None
        self.log_step = int(np.sqrt(data_loader.batch_size))

        self._load_pretrained_weights(**extra_args)  # load the pretrained weights of each subnetwork

    def _load_pretrained_weights(self, **extra_args):
        subnetwork1_checkpoint_path = extra_args.get('subnetwork1_checkpoint_path')
        subnetwork2_checkpoint_path = extra_args.get('subnetwork2_checkpoint_path')
        if subnetwork1_checkpoint_path:
            subnetwork1_checkpoint = torch.load(subnetwork1_checkpoint_path)
            if self.data_parallel:
                self.model.module.Subnetwork1.load_state_dict(subnetwork1_checkpoint['model'])
            else:
                self.model.Subnetwork1.load_state_dict(subnetwork1_checkpoint['model'])
            print('load subnetwork1_checkpoint from {} ...'.format(subnetwork1_checkpoint_path))
        if subnetwork2_checkpoint_path:
            subnetwork2_checkpoint = torch.load(subnetwork2_checkpoint_path)
            if self.data_parallel:
                self.model.module.Subnetwork2.load_state_dict(subnetwork2_checkpoint['model'])
            else:
                self.model.Subnetwork2.load_state_dict(subnetwork2_checkpoint['model'])
            print('load subnetwork2_checkpoint from {} ...'.format(subnetwork2_checkpoint_path))

    def _eval_metrics(self, DoP_pred, DoP, AoP_pred, AoP, S0_pred, S0):
        acc_metrics = np.zeros(len(self.metrics) * 3)
        for i, metric in enumerate(self.metrics):
            acc_metrics[i * 3] += metric(DoP_pred, DoP)
            self.writer.add_scalar('{}_DoP'.format(metric.__name__), acc_metrics[i * 3])
            acc_metrics[i * 3 + 1] += metric(AoP_pred, AoP)
            self.writer.add_scalar('{}_AoP'.format(metric.__name__), acc_metrics[i * 3 + 1])
            acc_metrics[i * 3 + 2] += metric(S0_pred, S0)
            self.writer.add_scalar('{}_S0'.format(metric.__name__), acc_metrics[i * 3 + 2])
        return acc_metrics

    def _train_epoch(self, epoch):
        """
        Training logic for an epoch

        :param epoch: Current training epoch.
        :return: A log that contains all information you want to save.

        Note:
            If you have additional information to record, for example:
                > additional_log = {"x": x, "y": y}
            merge it with log before return. i.e.
                > log = {**log, **additional_log}
                > return log

            The metrics in log must have the key 'metrics'.
        """
        # set the model to train mode
        self.model.train()

        total_loss = 0
        total_metrics = np.zeros(len(self.metrics) * 3)

        # start training
        for batch_idx, sample in enumerate(self.data_loader):
            self.writer.set_step((epoch - 1) * len(self.data_loader) + batch_idx)

            # get data and send them to GPU
            B1 = sample['B1'].to(self.device)
            B2 = sample['B2'].to(self.device)
            B3 = sample['B3'].to(self.device)
            B4 = sample['B4'].to(self.device)
            S0_hat, DoP_hat, AoP_hat = compute_S0_DoP_AoP(B1, B2, B3, B4)
            S1_hat, S2_hat = B1 - B3, B2 - B4
            S1_hat, S2_hat = (S1_hat + 1) / 2, (S2_hat + 1) / 2

            I1_gt = sample['I1'].to(self.device)
            I2_gt = sample['I2'].to(self.device)
            I3_gt = sample['I3'].to(self.device)
            I4_gt = sample['I4'].to(self.device)
            S0_gt, DoP_gt, AoP_gt = compute_S0_DoP_AoP(I1_gt, I2_gt, I3_gt, I4_gt)

            # get network output
            guiding_S0_pred, I1_pred, I2_pred, I3_pred, I4_pred = self.model(S0_hat, S1_hat, S2_hat, B1, B2, B3, B4)
            S0_pred, DoP_pred, AoP_pred = compute_S0_DoP_AoP(I1_pred, I2_pred, I3_pred, I4_pred)

            # visualization
            with torch.no_grad():
                if batch_idx % 100 == 0:
                    # save images to tensorboardX
                    self.writer.add_image('B1', make_grid(B1))
                    self.writer.add_image('B2', make_grid(B2))
                    self.writer.add_image('DoP_hat', make_grid(DoP_hat))
                    self.writer.add_image('AoP_hat', make_grid(AoP_hat))
                    self.writer.add_image('I1_pred', make_grid(I1_pred))
                    self.writer.add_image('I2_pred', make_grid(I2_pred))
                    self.writer.add_image('DoP_pred', make_grid(DoP_pred))
                    self.writer.add_image('AoP_pred', make_grid(AoP_pred))
                    self.writer.add_image('I1_gt', make_grid(I1_gt))
                    self.writer.add_image('I2_gt', make_grid(I2_gt))
                    self.writer.add_image('DoP_gt', make_grid(DoP_gt))
                    self.writer.add_image('AoP_gt', make_grid(AoP_gt))
                    self.writer.add_image('S0_hat', make_grid(S0_hat))
                    self.writer.add_image('guiding_S0_pred', make_grid(guiding_S0_pred))
                    self.writer.add_image('S0_pred', make_grid(S0_pred))
                    self.writer.add_image('S0_gt', make_grid(S0_gt))

            # train model
            self.optimizer.zero_grad()
            model_loss = self.loss(guiding_S0_pred, S0_gt, I1_pred, I2_pred, I3_pred, I4_pred, I1_gt, I2_gt, I3_gt,
                                   I4_gt)
            model_loss.backward()
            self.optimizer.step()

            # calculate total loss/metrics and add scalar to tensorboard
            self.writer.add_scalar('loss', model_loss.item())
            total_loss += model_loss.item()
            total_metrics += self._eval_metrics(DoP_pred, DoP_gt, AoP_pred, AoP_gt, S0_pred, S0_gt)

            # show current training step info
            if self.verbosity >= 2 and batch_idx % self.log_step == 0:
                self.logger.info(
                    'Train Epoch: {} [{}/{} ({:.0f}%)] loss: {:.6f}'.format(
                        epoch,
                        batch_idx * self.data_loader.batch_size,
                        self.data_loader.n_samples,
                        100.0 * batch_idx / len(self.data_loader),
                        model_loss.item(),  # it's a tensor, so we call .item() method
                    )
                )

        # turn the learning rate
        self.lr_scheduler.step()

        # get batch average loss/metrics as log and do validation
        log = {
            'loss': total_loss / len(self.data_loader),
            'metrics': (total_metrics / len(self.data_loader)).tolist()
        }
        if self.do_validation:
            val_log = self._valid_epoch(epoch)
            log = {**log, **val_log}

        return log

    def _valid_epoch(self, epoch):
        """
        Validate after training an epoch

        :return: A log that contains information about validation

        Note:
            The validation metrics in log must have the key 'val_metrics'.
        """
        # set the model to validation mode
        self.model.eval()

        total_val_loss = 0
        total_val_metrics = np.zeros(len(self.metrics) * 3)

        # start validating
        with torch.no_grad():
            for batch_idx, sample in enumerate(self.valid_data_loader):
                self.writer.set_step((epoch - 1) * len(self.valid_data_loader) + batch_idx, 'valid')

                # get data and send them to GPU
                B1 = sample['B1'].to(self.device)
                B2 = sample['B2'].to(self.device)
                B3 = sample['B3'].to(self.device)
                B4 = sample['B4'].to(self.device)
                S0_hat, DoP_hat, AoP_hat = compute_S0_DoP_AoP(B1, B2, B3, B4)
                S1_hat, S2_hat = B1 - B3, B2 - B4
                S1_hat, S2_hat = (S1_hat + 1) / 2, (S2_hat + 1) / 2

                I1_gt = sample['I1'].to(self.device)
                I2_gt = sample['I2'].to(self.device)
                I3_gt = sample['I3'].to(self.device)
                I4_gt = sample['I4'].to(self.device)
                S0_gt, DoP_gt, AoP_gt = compute_S0_DoP_AoP(I1_gt, I2_gt, I3_gt, I4_gt)

                # infer and calculate the loss
                # (N, C, H, W) GPU tensor
                guiding_S0_pred, I1_pred, I2_pred, I3_pred, I4_pred = self.model(S0_hat, S1_hat, S2_hat, B1, B2, B3, B4)
                S0_pred, DoP_pred, AoP_pred = compute_S0_DoP_AoP(I1_pred, I2_pred, I3_pred, I4_pred)
                loss = self.loss(guiding_S0_pred, S0_gt, I1_pred, I2_pred, I3_pred, I4_pred, I1_gt, I2_gt, I3_gt, I4_gt)

                # calculate total loss/metrics and add scalar to tensorboardX
                self.writer.add_scalar('loss', loss.item())
                total_val_loss += loss.item()
                total_val_metrics += self._eval_metrics(DoP_pred, DoP_gt, AoP_pred, AoP_gt, S0_pred, S0_gt)

        # add histogram of model parameters to the tensorboard
        for name, p in self.model.named_parameters():
            self.writer.add_histogram(name, p, bins='auto')

        return {
            'val_loss': total_val_loss / len(self.valid_data_loader),
            'val_metrics': (total_val_metrics / len(self.valid_data_loader)).tolist()
        }
