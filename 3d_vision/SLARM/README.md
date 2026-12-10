# 在昇腾Atlas A3 / Ascend 950DT平台上适配SLARM模型的推理

SLARM（Streaming and Language-Aligned Reconstruction Model for Dynamic Scenes）是发表于CVPR 2026的前馈式动态场景重建模型，能够从稀疏多视角序列中统一实现动态场景重建、语义理解与实时流式推理。模型联合学习**3D高斯**与**场景流**，支持实时渲染与语义分割。本项目旨在提供SLARM的NPU适配版本，方便用户能够在昇腾生态上直接使用SLARM。

SLARM在动态估计、渲染质量、场景解析等多项任务上达到**SOTA**水平，相比已有方法运动精度提升**21%**，重建PSNR提升**1.6 dB**，分割mIoU提升**20%**。

本样例支持在昇腾 Atlas A3（910C）与 Ascend 950DT（Atlas A5）环境上的推理。

## 执行样例


### 环境准备

| 项目 | 要求 |
| :--- | :--- |
| 硬件 | Atlas A3训练推理系列产品 / Ascend 950DT |
| CANN版本 | 9.2.0（`gauss-splat` 要求 9.1.0 及以上，本样例指定 9.2.0） |
| Python | 实测 3.12，其他版本需与 gauss-splat、PyTorch 和 torch_npu 配套 |
| PyTorch | 配套 CANN 版本，>= 2.12.0（推荐 2.13.0） |
| torch_npu | 配套 torch 版本，>= 2.12.0（推荐 2.13.0） |

> **说明**：Python、PyTorch 与 torch_npu 需使用配套版本。请参考 [Ascend/pytorch 版本配套关系](https://gitcode.com/Ascend/pytorch)，并从 [Ascend Extension for PyTorch 下载页](https://www.hiascend.com/developer/software/ai-frameworks/pytorch/download)获取对应插件。

#### Atlas A3 环境
1. 安装 CANN 9.2.0。Linux aarch64 环境请下载 [Toolkit 开发套件](https://ascend-repo.obs.cn-east-2.myhuaweicloud.com/CANN/CANN%209.2.0/Ascend-cann-toolkit_9.2.0_linux-aarch64.run) 和 [A3 算子包](https://ascend-repo.obs.cn-east-2.myhuaweicloud.com/CANN/CANN%209.2.0/Ascend-cann-A3-ops_9.2.0_linux-aarch64.run)，并参考 [CANN 安装指南](https://www.hiascend.com/cann/download)完成安装。
2. 编译 `torch-scatter` 前先加载 CANN 环境变量，使 `torch_npu` 能找到 `libhccl.so`（以下以 `/usr/local/Ascend` 为安装目录）：
    ```shell
    source /usr/local/Ascend/cann-9.2.0/set_env.sh
    ```
3. 创建 Python 3.12 环境并安装配套 `torch`、`torchvision`、`torch_npu` 与 `torch-scatter`（ARM 环境下请显式指定 `+cpu` 与 PyTorch CPU 源，避免误拉 PyPI 默认 CUDA 包导致与 `torch_npu` 冲突）：
    ```shell
    conda create -n SLARM python=3.12 -y
    conda activate SLARM

    pip install torch==2.13.0+cpu torchvision==0.28.0+cpu --index-url https://download.pytorch.org/whl/cpu
    pip install torch-npu==2.13.0
    pip install torch-scatter==2.1.2 --no-build-isolation
    ```
4. 编译安装渲染算子包 `gauss_splat`（来自 [cann/gauss-splat](https://gitcode.com/cann/gauss-splat) 仓库 `release_cann9.2.0` 分支；需 `cmake >= 3.19.0`）。`--python` 指定当前环境的 Python 版本（支持 3.12、3.13、3.14）。编译生成的 wheel 位于 `dist/`。安装后退出算子源码目录，再运行样例。
    ```shell
    pip install "numpy>=1.26.0,<2.0.0" decorator sympy scipy attrs cloudpickle psutil synr==0.5.0 tornado cmake pyyaml expecttest protobuf pytest
    git clone -b release_cann9.2.0 https://gitcode.com/cann/gauss-splat.git
    cd gauss-splat
    bash build.sh --python=3.12
    pip install dist/*.whl --force-reinstall --no-deps
    cd ..
    ```

#### Ascend 950DT 环境
1. 安装 CANN 9.2.0。Linux aarch64 环境请下载 [Toolkit 开发套件](https://ascend-repo.obs.cn-east-2.myhuaweicloud.com/CANN/CANN%209.2.0/Ascend-cann-toolkit_9.2.0_linux-aarch64.run) 和 [950 算子包](https://ascend-repo.obs.cn-east-2.myhuaweicloud.com/CANN/CANN%209.2.0/Ascend-cann-950-ops_9.2.0_linux-aarch64.run)，并参考 [CANN 安装指南](https://www.hiascend.com/cann/download)完成安装。
2. 编译 `torch-scatter` 前先加载 CANN 环境变量，使 `torch_npu` 能找到 `libhccl.so`（以下以 `/usr/local/Ascend` 为安装目录）：
    ```shell
    source /usr/local/Ascend/cann-9.2.0/set_env.sh
    ```
3. 创建 Python 3.12 环境并安装统一版本的 PyTorch、torch_npu 与 `torch-scatter`：
    ```shell
    conda create -n SLARM python=3.12 -y
    conda activate SLARM

    pip install torch==2.13.0+cpu torchvision==0.28.0+cpu --index-url https://download.pytorch.org/whl/cpu
    pip install torch-npu==2.13.0
    pip install torch-scatter==2.1.2 --no-build-isolation
    ```
4. 编译安装渲染算子包 `gauss_splat`（来自 [cann/gauss-splat](https://gitcode.com/cann/gauss-splat) 仓库 `release_cann9.2.0` 分支；需 `cmake >= 3.19.0`）。`--python` 指定当前环境的 Python 版本（支持 3.12、3.13、3.14），**Ascend 950DT 编译时必须加 `--a5`**。编译生成的 wheel 位于 `dist/`。安装后退出算子源码目录，再运行样例。
    ```shell
    pip install "numpy>=1.26.0,<2.0.0" decorator sympy scipy attrs cloudpickle psutil synr==0.5.0 tornado cmake pyyaml expecttest protobuf pytest
    git clone -b release_cann9.2.0 https://gitcode.com/cann/gauss-splat.git
    cd gauss-splat
    bash build.sh --python=3.12 --a5
    pip install dist/*.whl --force-reinstall --no-deps
    cd ..
    ```

### 网络模型代码准备
- 下载本仓库代码
    ```shell
    git clone https://gitcode.com/cann/cann-recipes-embodied-ai.git
    ```
- 进入本项目目录
    ```shell
    cd cann-recipes-embodied-ai/3d_vision/SLARM
    ```
- 安装Python依赖（默认环境中已安装 `torch`、`torch_npu` 与配套 `torchvision`；国内环境可附加 `-i https://mirrors.huaweicloud.com/repository/pypi/simple` 加速）
    ```shell
    pip install -r requirements_npu.txt
    ```
    若导入 `torch_npu` 时提示找不到 `liburma.so.0`，或导入 `open3d` 时提示找不到 `libGL.so.1`、`libEGL.so.1`，请确认已安装提供对应动态库的运行时软件包，并检查动态库搜索路径。

- 安装用于语义对齐的CLIP
    ```shell
    pip install git+https://github.com/openai/CLIP.git
    ```

### 数据集和模型权重

**Waymo数据集**
- **数据预处理环境说明：** 本案例的模型推理与Waymo原始数据预处理使用不同环境。由于`waymo-open-dataset-tf-2-11-0==1.6.1`官方仅提供Linux x86_64 wheel，当前请在**Linux x86_64 + Python 3.10**环境中完成Waymo数据预处理。完成后，将生成的数据复制或挂载到 Atlas A3/910C 或 Ascend 950DT 环境进行模型推理和评测。使用本案例提供的已预处理demo数据时，可跳过该步骤。

- 准备Waymo Open Dataset【全量数据集，也可使用我们提供的demo数据快速实现】，请参考[Waymo数据说明](docs/WAYMO.md)。

- 我们提供了SLARM的权重和demo数据集，用户可以以下链接获取：[权重和demo数据集](https://cann-ai.obs.cn-north-4.myhuaweicloud.com/cann-recipes-embodied-ai/SLARM/SLARM.zip)。

## 执行推理
本项目已将推理所需的NPU环境变量、性能优化配置及模型参数封装在 `inference.sh` 和 `evaluation.sh` 脚本中，分别用于生成可视化结果和评测指标。

使用我们提供的样例数据集执行以下命令：

```bash
bash inference.sh # 出可视化结果
bash evaluation.sh # 出评测指标
```

> **提示：**
> - 使用脚本前，需要配置以下路径参数（目前为占位符；解压 `SLARM.zip` 后对应相对路径如下）：
>   - `DATA_ROOT`：数据集根目录路径（如 `out_etrans/datasets/SLARM_data_demo`）
>   - `CKPT_PTH`：SLARM checkpoint 权重路径（如 `out_etrans/model/ckpt_003999.pth`）
>   - `--lseg_model_scratch_path`：LSeg 模型 scratch 权重路径（`inference.sh` 中，如 `out_etrans/model/lseg/lseg_model_scratch.pth`）
>   - `--lseg_model_pretrained_path`：LSeg 模型预训练权重路径（`inference.sh` 中，如 `out_etrans/model/lseg/lseg_model_pretrained_replace_1x1conv_with_linear.pth`）
> - 两个脚本默认使用设备 0，如需使用其他卡，请修改两个脚本中的 `ASCEND_RT_VISIBLE_DEVICES`。
> - 若在多网卡环境中执行 `torchrun` 时遇到 `hcclGetRootInfo` 报错，请将 `HCCL_IF_IP` 设为通信网卡的 IP，并确认 HCCL 白名单允许该地址。

使用我们提供的 Waymo 样例数据集运行 `evaluation.sh`，Atlas A3 的完整评测输出如下：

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

各平台实测对比汇总如下：

| 平台 | PSNR（dB） | SSIM | 深度 RMSE（0.01–100 米） | Flow EPE | 语义 mIoU | 语义准确率 |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: |
| **Atlas A3** | 27.3068 | 0.8419 | 1.9343 | 0.1406 | 0.6054 | 0.9024 |
| **Ascend 950DT** | 27.3220 | 0.8431 | 1.9353 | 0.1415 | 0.5996 | 0.9013 |

## 与其他模型的性能对比

#### 表1：与 SOTA 方法在 WOD 数据集上的对比

我们对比了光写实性和几何指标。PSNR、SSIM 和深度 RMSE（D-RMSE）结果如下。SLARM-F 表示使用全注意力的离线模式，SLARM-W 表示使用窗口注意力的在线模式。

| 方法 | Dynamic-only |  |  | Full image† |  |  |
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

*注：*: 由我们复现。†: 非天空区域。

#### 表2：语义分割性能定量对比

SLARM 在所有方法中实现了最佳的 mIoU 和准确率。

| 方法 | mIoU↑ | Acc↑ |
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
