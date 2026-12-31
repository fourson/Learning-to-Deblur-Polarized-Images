# Learning to Deblur Polarized Images

By Chu Zhou, Minggui Teng, Xinyu Zhou, Chao Xu, Imari Sato, Boxin Shi
![Network](Network.png)

[PDF](https://link.springer.com/content/pdf/10.1007/s11263-025-02459-7.pdf) | [SUPP](https://static-content.springer.com/esm/art%3A10.1007%2Fs11263-025-02459-7/MediaObjects/11263_2025_2459_MOESM1_ESM.pdf)

## Abstract
A polarization camera can capture four linear polarized images with different polarizer angles in a single shot, which is useful in polarization-based vision applications since the degree of linear polarization (DoLP) and the angle of linear polarization (AoLP) can be directly computed from the captured polarized images. However, since the on-chip micro-polarizers block part of the light so that the sensor often requires a longer exposure time, the captured polarized images are prone to motion blur caused by camera shakes, leading to noticeable degradation in the computed DoLP and AoLP. Deblurring methods for conventional images often show degraded performance when handling the polarized images since they only focus on deblurring without considering the polarization constraints. In this paper, we propose a polarized image deblurring pipeline to solve the problem in a polarization-aware manner by adopting a divide-and-conquer strategy to explicitly decompose the problem into two less ill-posed sub-problems, and design a two-stage neural network to handle the two sub-problems respectively. Experimental results show that our method achieves state-of-the-art performance on both synthetic and real-world images, and can improve the performance of polarization-based vision applications such as image dehazing and reflection removal.

## Prerequisites
* Linux Distributions (tested on Ubuntu 20.04).
* NVIDIA GPU and CUDA cuDNN
* Python >= 3.7
* Pytorch >= 1.10.0
* cv2
* numpy
* tqdm
* tensorboardX (for training visualization)

## Resources

Download the files you need from [OneDrive](https://1drv.ms/f/c/e180bd5b5c33fc7c/IgCHgBCPXHC2RJMS9xgouWgDAQRimBzS_SCycfFx0EndJsA). All paths below are relative to the repository root.

| File in OneDrive | Contents | Setup |
| --- | --- | --- |
| `full.pth` | Pre-trained deblurring model | Save as `checkpoint/full.pth`. |
| `DeblurPolSourceFiles.zip` | Source images for the synthetic dataset | Extract in the repository root. |
| `real_dataset.zip` | Real blurred images | Extract into `data/real/`. |

## Inference and visualization
* For inference on your own images, you only need `checkpoint/full.pth`.
* Use `python execute/infer_full.py -r checkpoint/full.pth --data_dir <path_to_input_data> --result_dir <path_to_result_data> --data_loader_type InferDataLoader default` for inference
* Use `notebooks/compute_pol_param.py` to obtain the DoP, AoP, and S0 from the output polarized images
* Use `notebooks/visualize_dop.py`, `notebooks/visualize_aop.py`, and `notebooks/visualize_S0.py` to visualize the DoP, AoP, and S0

## Dataset
* Synthetic dataset
  * We provide the source images in `DeblurPolSourceFiles.zip`. Extract the archive in the repository root, then run the following commands from that directory to generate the synthetic training and test sets.
  ```bash
  (cd scripts && PYTHONPATH=.. python make_dataset_for_train.py && PYTHONPATH=.. python make_dataset_for_test.py)
  ```
* Real dataset
  * Extract `real_dataset.zip` into `data/real/` so that the four image directories are `data/real/B1/` through `data/real/B4/`.

## Training
* Train the first stage (unpolarized image estimator) and second stage (polarized image reconstructor) independently:
  * Run `python execute/train.py -c config/subnetwork1.json` and `python execute/train.py -c config/subnetwork2.json` 
* Then, train the entire network in an end-to-end manner:
  * Run `python execute/train.py -c config/full.json --subnetwork1_checkpoint_path <path_to_subnetwork1_checkpoint> --subnetwork2_checkpoint_path <path_to_subnetwork2_checkpoint>` 

## About the metrics
* To align with previous works, we compute PSNR/SSIM following these steps:
  * For S0 (in the range of [0, 2])
    * Divide it by 2 to normalize its values to [0, 1]
    * Compute PSNR/SSIM
  * For DoP (in the range of [0, 1])
    * Average three color channels into a single average channel
    * Copy the average channel back to three channel
    * Compute PSNR/SSIM
  * For AoP (in the range of [0, pi])
    * Divide it by pi to normalize its values to [0, 1]
    * Average three color channels into a single average channel
    * Copy the average channel back to three channel
    * Compute PSNR/SSIM

## Citation
If you find this work helpful to your research, please cite:
```bibtex
@article{zhou2025learning,
  title = {Learning to Deblur Polarized Images},
  author = {Zhou, Chu and Teng, Minggui and Zhou, Xinyu and Xu, Chao and Sato, Imari and Shi, Boxin},
  journal = {International Journal of Computer Vision},
  volume = {133},
  number = {9},
  pages = {5976--5991},
  year = {2025}
}
```