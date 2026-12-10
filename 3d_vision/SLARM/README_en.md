# Adapting the SLARM Model for Inference on Ascend Atlas A3 / Ascend 950DT

SLARM (Streaming and Language-Aligned Reconstruction Model for Dynamic Scenes) is a feed-forward dynamic scene reconstruction model published at CVPR 2026. It unifies dynamic scene reconstruction, semantic understanding, and real-time streaming inference from sparse multi-view sequences. The model jointly learns **3D Gaussians** and **scene flow**, supporting real-time rendering and semantic segmentation. This project provides an NPU-adapted version of SLARM, enabling users to run SLARM directly within the Ascend ecosystem.

SLARM achieves **SOTA** performance across multiple tasks including motion estimation, rendering quality, and scene parsing. Compared with existing methods, it improves motion accuracy by **21%**, reconstruction PSNR by **1.6 dB**, and segmentation mIoU by **20%**.

This sample supports inference on Ascend Atlas A3 (910C) and Ascend 950DT (Atlas A5).

## Running the Sample


### Environment Setup

| Item | Requirement |
| :--- | :--- |
| Hardware | Atlas A3 training/inference series / Ascend 950DT |
| CANN | 9.2.0 (`gauss-splat` requires 9.1.0 or later) |
| Python | 3.12 tested. For other versions, check compatibility with gauss-splat, PyTorch and torch_npu. |
| PyTorch | Matching CANN version, >= 2.12.0 (2.13.0 recommended) |
| torch_npu | Matching torch version, >= 2.12.0 (2.13.0 recommended) |

> Use compatible versions of Python, PyTorch and `torch_npu`. Check the [Ascend/pytorch compatibility information](https://gitcode.com/Ascend/pytorch) and download the matching plugin from the [Ascend Extension for PyTorch download page](https://www.hiascend.com/developer/software/ai-frameworks/pytorch/download).

#### Atlas A3 Environment
1. Install CANN 9.2.0. On Linux aarch64, download the [CANN Toolkit](https://ascend-repo.obs.cn-east-2.myhuaweicloud.com/CANN/CANN%209.2.0/Ascend-cann-toolkit_9.2.0_linux-aarch64.run) and the [A3 operator package](https://ascend-repo.obs.cn-east-2.myhuaweicloud.com/CANN/CANN%209.2.0/Ascend-cann-A3-ops_9.2.0_linux-aarch64.run), then follow the [CANN installation guide](https://www.hiascend.com/cann/download).
2. Load the CANN environment before building `torch-scatter` so `torch_npu` can find `libhccl.so`. The example assumes CANN is installed under `/usr/local/Ascend`.
    ```shell
    source /usr/local/Ascend/cann-9.2.0/set_env.sh
    ```
3. Create a Python 3.12 environment and install matching `torch`, `torchvision`, `torch_npu`, and `torch-scatter` (on ARM/aarch64, explicitly specify `+cpu` and the PyTorch CPU wheel index to avoid pulling PyPI CUDA wheels that conflict with `torch_npu`):
    ```shell
    conda create -n SLARM python=3.12 -y
    conda activate SLARM

    pip install torch==2.13.0+cpu torchvision==0.28.0+cpu --index-url https://download.pytorch.org/whl/cpu
    pip install torch-npu==2.13.0
    pip install torch-scatter==2.1.2 --no-build-isolation
    ```
4. Build and install `gauss_splat` from the `release_cann9.2.0` branch of [cann/gauss-splat](https://gitcode.com/cann/gauss-splat) with CMake 3.19.0 or later. Set `--python` to the Python version in your environment (3.12, 3.13 or 3.14). The build writes the wheel to `dist/`. After installing it, leave the operator source directory before running the sample.
    ```shell
    pip install "numpy>=1.26.0,<2.0.0" decorator sympy scipy attrs cloudpickle psutil synr==0.5.0 tornado cmake pyyaml expecttest protobuf pytest
    git clone -b release_cann9.2.0 https://gitcode.com/cann/gauss-splat.git
    cd gauss-splat
    bash build.sh --python=3.12
    pip install dist/*.whl --force-reinstall --no-deps
    cd ..
    ```

#### Ascend 950DT Environment
1. Install CANN 9.2.0. On Linux aarch64, download the [CANN Toolkit](https://ascend-repo.obs.cn-east-2.myhuaweicloud.com/CANN/CANN%209.2.0/Ascend-cann-toolkit_9.2.0_linux-aarch64.run) and the [950 operator package](https://ascend-repo.obs.cn-east-2.myhuaweicloud.com/CANN/CANN%209.2.0/Ascend-cann-950-ops_9.2.0_linux-aarch64.run), then follow the [CANN installation guide](https://www.hiascend.com/cann/download).
2. Load the CANN environment before building `torch-scatter` so `torch_npu` can find `libhccl.so`. The example assumes CANN is installed under `/usr/local/Ascend`.
    ```shell
    source /usr/local/Ascend/cann-9.2.0/set_env.sh
    ```
3. Create a Python 3.12 environment and install the unified PyTorch stack, `torch_npu`, and `torch-scatter`:
    ```shell
    conda create -n SLARM python=3.12 -y
    conda activate SLARM

    pip install torch==2.13.0+cpu torchvision==0.28.0+cpu --index-url https://download.pytorch.org/whl/cpu
    pip install torch-npu==2.13.0
    pip install torch-scatter==2.1.2 --no-build-isolation
    ```
4. Build and install `gauss_splat` from the `release_cann9.2.0` branch of [cann/gauss-splat](https://gitcode.com/cann/gauss-splat) with CMake 3.19.0 or later. Set `--python` to the Python version in your environment (3.12, 3.13 or 3.14). **Include `--a5` when building for Ascend 950DT.** The build writes the wheel to `dist/`. After installing it, leave the operator source directory before running the sample.
    ```shell
    pip install "numpy>=1.26.0,<2.0.0" decorator sympy scipy attrs cloudpickle psutil synr==0.5.0 tornado cmake pyyaml expecttest protobuf pytest
    git clone -b release_cann9.2.0 https://gitcode.com/cann/gauss-splat.git
    cd gauss-splat
    bash build.sh --python=3.12 --a5
    pip install dist/*.whl --force-reinstall --no-deps
    cd ..
    ```

### Preparing the Model Code
- Clone this repository
    ```shell
    git clone https://gitcode.com/cann/cann-recipes-embodied-ai.git
    ```
- Enter the project directory
    ```shell
    cd cann-recipes-embodied-ai/3d_vision/SLARM
    ```
- Install Python dependencies (assuming `torch`, `torch_npu`, and matching `torchvision` are already installed; you may append `-i https://mirrors.huaweicloud.com/repository/pypi/simple` for faster downloads in China)
    ```shell
    pip install -r requirements_npu.txt
    ```
    If importing `torch_npu` reports a missing `liburma.so.0`, or importing `open3d` reports a missing `libGL.so.1` or `libEGL.so.1`, check that the runtime package providing the missing library is installed and that the library is on the shared library search path.

- Install CLIP for semantic alignment
    ```shell
    pip install git+https://github.com/openai/CLIP.git
    ```

### Datasets and Model Weights

**Waymo Dataset**
- **Data preprocessing environment:** Model inference and raw Waymo data preprocessing use separate environments. Because the official `waymo-open-dataset-tf-2-11-0==1.6.1` package only provides Linux x86_64 wheels, Waymo preprocessing should currently be performed on **Linux x86_64 with Python 3.10**. Copy or mount the generated data to the Atlas A3/910C or Ascend 950DT environment for inference and evaluation. This step can be skipped when using the provided preprocessed demo data.

- Prepare the Waymo Open Dataset [the full dataset, or you can use our provided demo data for a quick start]. Please refer to the [Waymo data guide](docs/WAYMO.md).

- We provide the SLARM weights and demo dataset, which users can obtain from the following link: [weights and demo dataset](https://cann-ai.obs.cn-north-4.myhuaweicloud.com/cann-recipes-embodied-ai/SLARM/SLARM.zip).

## Running Inference
The `inference.sh` and `evaluation.sh` scripts set the NPU environment variables, performance options and model parameters for visualization and evaluation, respectively.

Run the following commands with the provided sample dataset.

```bash
bash inference.sh # produce visualization results
bash evaluation.sh # produce evaluation metrics
```

> **Note:**
> - Before using the scripts, you need to configure the following path parameters (currently placeholders; after unzipping `SLARM.zip`, the corresponding relative paths are shown below):
>   - `DATA_ROOT`: root directory path of the dataset (e.g., `out_etrans/datasets/SLARM_data_demo`)
>   - `CKPT_PTH`: path to the SLARM checkpoint weights (e.g., `out_etrans/model/ckpt_003999.pth`)
>   - `--lseg_model_scratch_path`: path to the LSeg model scratch weights (in `inference.sh`, e.g., `out_etrans/model/lseg/lseg_model_scratch.pth`)
>   - `--lseg_model_pretrained_path`: path to the LSeg model pretrained weights (in `inference.sh`, e.g., `out_etrans/model/lseg/lseg_model_pretrained_replace_1x1conv_with_linear.pth`)
> - Both scripts default to device 0. To use another device, set `ASCEND_RT_VISIBLE_DEVICES` in both scripts.
> - If `torchrun` reports `hcclGetRootInfo` on a system with multiple network interfaces, set `HCCL_IF_IP` to the IP address of the communication interface and check that the HCCL whitelist permits that address.

The following is the full output from running `evaluation.sh` on Atlas A3 with the provided Waymo sample dataset.

```text
Average PSNR: 27.3068
Average SSIM: 0.8419
Average Depth RMSE (0.01-100m): 1.9343
Average Depth RMSE (100-200m): -1.0000
Average Depth RMSE (0.01-200m): 1.9343
Average Occupied PSNR: 27.4184
Average Occupied SSIM: 0.8366
Average Dynamic PSNR: 24.8739
Average Dynamic SSIM: 0.7683
Average Dynamic Depth RMSE (0.01-100m): 2.9485
Average Dynamic Depth RMSE (100-200m): -1.0000
Average Dynamic Depth RMSE (0.01-200m): 2.9485
Evaluated on 468 samples.
Valid depth samples (0.01-100m): 468
Valid depth samples (100-200m): 0
Valid dynamic depth samples (0.01-100m): 450
Valid dynamic depth samples (100-200m): 0


flow:
Average Flow EPE: 0.1406
Average Flow Acc Strict: 80.5886
Average Flow Acc Relax: 85.1571
Average Flow Angle: 0.3104
Average Flow RMSE: 0.2307
Evaluated on 182.0 samples.


segment:
Average Semantic mIOU: 0.6054
Average Semantic Accuracy: 0.9024
Evaluated on 21.0 samples.
```

Comparison across platforms:

| Platform | PSNR (dB) | SSIM | Depth RMSE (0.01–100 m) | Flow EPE | Semantic mIoU | Semantic accuracy |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: |
| **Atlas A3** | 27.3068 | 0.8419 | 1.9343 | 0.1406 | 0.6054 | 0.9024 |
| **Ascend 950DT** | 27.3220 | 0.8431 | 1.9353 | 0.1415 | 0.5996 | 0.9013 |

## Performance Comparison with Other Models

#### Table 1: Comparison with SOTA methods on the WOD dataset

We compare photorealistic and geometric metrics. The PSNR, SSIM, and depth RMSE (D-RMSE) results are shown below. SLARM-F denotes the offline mode using full attention, and SLARM-W denotes the online mode using window attention.

| Method | Dynamic-only |  |  | Full image† |  |  |
|------|--------------|--------------|--------------|--------------|--------------|--------------|
|  | PSNR↑ | SSIM↑ | D-RMSE↓ | PSNR↑ | SSIM↑ | D-RMSE↓ |
| LGM | 17.36 | 0.216 | 11.09 | 18.53 | 0.447 | 9.07 |
| LGM* | 19.58 | 0.443 | 9.43 | 23.59 | 0.691 | 8.02 |
| GS-LRM* | 20.02 | 0.520 | 9.95 | 25.18 | 0.753 | 7.94 |
| MapAnything | - | - | - | - | - | 13.53 |
| STORM* | 22.03 | 0.623 | 7.50 | 25.86 | 0.804 | 5.47 |
| **Ours** |  |  |  |  |  |  |
| SLARM-W | **23.20** | **0.676** | **6.38** | **27.30** | **0.825** | **4.75** |
| SLARM-F | 23.51 | 0.691 | 6.16 | 27.49 | 0.828 | 4.57 |

*Notes:* \*: reproduced by us. †: non-sky regions.

#### Table 2: Quantitative comparison of semantic segmentation performance

SLARM achieves the best mIoU and accuracy among all methods.

| Method | mIoU↑ | Acc↑ |
|------|-------|------|
| EfficientViT-Seg | 0.4352 | 0.7637 |
| Mask2Former-R50 | 0.4429 | 0.7082 |
| SegMAN | 0.4567 | 0.7186 |
| SegFormer | 0.4660 | 0.7572 |
| OffSeg-B | 0.4612 | 0.7417 |
| OffSeg-L | 0.4868 | 0.7635 |
| LSeg | 0.4876 | 0.7976 |
| Mask2Former-Swin | 0.5505 | 0.8192 |
| **SLARM** | **0.6663** | **0.8923** |


## Citation
```bibtex
@InProceedings{Qiu_2026_CVPR,
    author    = {Qiu, Zhicheng and Meng, Jiarui and Luo, Tong-an and Huang, Yican and Feng, Xuan and Li, Xuanfu and Xu, Zhan},
    title     = {SLARM: Streaming and Language-Aligned Reconstruction Model for Dynamic Scenes},
    booktitle = {Proceedings of the IEEE/CVF Conference on Computer Vision and Pattern Recognition (CVPR)},
    month     = {June},
    year      = {2026},
    pages     = {29023-29034}
}
```
