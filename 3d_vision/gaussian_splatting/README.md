# 基于昇腾平台的3D Gaussian Splatting的训推优化实践
3D Gaussian Splatting(3DGS)是2023年由法国和德国研究人员提出的一种可微渲染算法，以3D高斯椭球为核心图元，通过可微光栅化完成三维场景的重建与渲染，打破传统建模“速度与保真度不可兼得”的瓶颈。本项目旨在提供3DGS的昇腾适配版本。

本项目基于NPU主要实现了以下优化点，具体内容可至[NPU 3DGS训推优化实践](../../docs/3d_vision/gaussian_splatting/)查看：
- Alpha-blending优化算法及融合算子实现优化；
- 视锥剔除融合算子优化；
- Gaussian负载均衡优化；
- Precise Intersection融合算子优化。
## 执行样例
本样例支持昇腾 Atlas A2 与 Ascend 950DT（Atlas A5）环境的单卡训练和推理。
### 环境准备

| 项目 | 要求 |
| :--- | :--- |
| 硬件 | Atlas A2训练推理系列产品 / Ascend 950DT |
| CANN版本 | 9.2.0（`gauss-splat` 要求 9.1.0 及以上，本样例指定 9.2.0） |
| Python | 实测 3.12，其他版本需与 gauss-splat、PyTorch 和 torch_npu 配套 |
| PyTorch | 配套 CANN 版本，>= 2.12.0（推荐 2.13.0） |
| torch_npu | 配套 torch 版本，>= 2.12.0（推荐 2.13.0） |

> **说明**：Python、PyTorch 与 torch_npu 需使用配套版本。请参考 [Ascend/pytorch 版本配套关系](https://gitcode.com/Ascend/pytorch)，并从 [Ascend Extension for PyTorch 下载页](https://www.hiascend.com/developer/software/ai-frameworks/pytorch/download)获取对应插件。

#### Atlas A2 环境
1. 安装 CANN 9.2.0。Linux aarch64 环境请下载 [Toolkit 开发套件](https://ascend-repo.obs.cn-east-2.myhuaweicloud.com/CANN/CANN%209.2.0/Ascend-cann-toolkit_9.2.0_linux-aarch64.run) 和 [910b 算子包](https://ascend-repo.obs.cn-east-2.myhuaweicloud.com/CANN/CANN%209.2.0/Ascend-cann-910b-ops_9.2.0_linux-aarch64.run)，并参考 [CANN 安装指南](https://www.hiascend.com/cann/download)完成安装。
2. 创建 Python 3.12 环境并安装统一版本的 PyTorch 与 torch_npu（ARM 环境下请显式指定 `+cpu` 与 PyTorch CPU 源安装 `torch` 和配套 `torchvision`，避免误拉 PyPI 默认 CUDA 包导致与 `torch_npu` 冲突）：
```bash
conda create -n 3dgs python=3.12 -y
conda activate 3dgs

pip install torch==2.13.0+cpu torchvision==0.28.0+cpu --index-url https://download.pytorch.org/whl/cpu
pip install torch-npu==2.13.0
```
3. 加载 CANN 环境变量（以下以 `/usr/local/Ascend` 为安装目录）：
```bash
source /usr/local/Ascend/cann-9.2.0/set_env.sh
```
4. 编译安装渲染算子包 `gauss_splat`（来自 [cann/gauss-splat](https://gitcode.com/cann/gauss-splat) 仓库 `release_cann9.2.0` 分支；需 `cmake >= 3.19.0`）。`--python` 指定当前环境的 Python 版本（支持 3.12、3.13、3.14）。编译生成的 wheel 位于 `dist/`。安装后退出算子源码目录，再运行样例。
```bash
pip install "numpy>=1.26.0,<2.0.0" decorator sympy scipy attrs cloudpickle psutil synr==0.5.0 tornado cmake pyyaml expecttest protobuf pytest
git clone -b release_cann9.2.0 https://gitcode.com/cann/gauss-splat.git
cd gauss-splat
bash build.sh --python=3.12
pip install dist/*.whl --force-reinstall --no-deps
cd ..
```

#### Ascend 950DT 环境
1. 安装 CANN 9.2.0。Linux aarch64 环境请下载 [Toolkit 开发套件](https://ascend-repo.obs.cn-east-2.myhuaweicloud.com/CANN/CANN%209.2.0/Ascend-cann-toolkit_9.2.0_linux-aarch64.run) 和 [950 算子包](https://ascend-repo.obs.cn-east-2.myhuaweicloud.com/CANN/CANN%209.2.0/Ascend-cann-950-ops_9.2.0_linux-aarch64.run)，并参考 [CANN 安装指南](https://www.hiascend.com/cann/download)完成安装。
2. 创建 Python 3.12 环境并安装统一版本的 PyTorch 与 torch_npu：
```bash
conda create -n 3dgs python=3.12 -y
conda activate 3dgs

pip install torch==2.13.0+cpu torchvision==0.28.0+cpu --index-url https://download.pytorch.org/whl/cpu
pip install torch-npu==2.13.0
```
3. 加载 CANN 环境变量（以下以 `/usr/local/Ascend` 为安装目录）：
```bash
source /usr/local/Ascend/cann-9.2.0/set_env.sh
```

   若导入 `torch_npu` 时提示找不到 `liburma.so.0`，请确认已安装提供该动态库的运行时软件包，并检查动态库搜索路径。

4. 编译安装渲染算子包 `gauss_splat`（来自 [cann/gauss-splat](https://gitcode.com/cann/gauss-splat) 仓库 `release_cann9.2.0` 分支；需 `cmake >= 3.19.0`）。`--python` 指定当前环境的 Python 版本（支持 3.12、3.13、3.14），**Ascend 950DT 编译时必须加 `--a5`**。编译生成的 wheel 位于 `dist/`。安装后退出算子源码目录，再运行样例。
```bash
pip install "numpy>=1.26.0,<2.0.0" decorator sympy scipy attrs cloudpickle psutil synr==0.5.0 tornado cmake pyyaml expecttest protobuf pytest
git clone -b release_cann9.2.0 https://gitcode.com/cann/gauss-splat.git
cd gauss-splat
bash build.sh --python=3.12 --a5
pip install dist/*.whl --force-reinstall --no-deps
cd ..
```

### python外部依赖安装
克隆本仓库后进入样例目录安装依赖（默认环境中已安装 `torch`、`torch_npu` 与配套 `torchvision`；国内环境可附加 `-i https://mirrors.huaweicloud.com/repository/pypi/simple` 加速）：
```bash
git clone https://gitcode.com/cann/cann-recipes-embodied-ai.git
cd cann-recipes-embodied-ai/3d_vision/gaussian_splatting
pip install -r requirements.txt

# 若处于受限网络环境无法直连 GitHub，可先手动下载 pycolmap 固定 commit 源码包离线安装，再安装其余依赖：
# pip install --no-deps --no-build-isolation /path/to/pycolmap-COMMIT_ID.tar.gz
# pip install -r <(grep -v "pycolmap" requirements.txt)
```
### 数据集准备

在`3d_vision/gaussian_splatting`路径下执行：
```
python datasets/download_dataset.py
```
数据集会被下载并解压到`3d_vision/gaussian_splatting/data/360_v2`路径下。

### 快速启动
本样例准备了单卡环境下的训练和推理脚本。请先按对应设备环境的第 3 步加载 CANN 环境变量。

**运行训练脚本：**
```
ASCEND_RT_VISIBLE_DEVICES=1 python train.py
```
`ASCEND_RT_VISIBLE_DEVICES=1`指定npu设备1卡，不指定则默认启动0卡。模型训推的配置文件为`rasterization/config.py`，`--data_dir`指定训练数据集路径，默认为`data/360_v2/garden`，`--result_dir`指定训练结果输出路径，默认为`results/garden`。
```
python train.py --data_dir data/360_v2/bonsai --result_dir results/bonsai
```


**运行推理脚本：**
```
python train.py --data_dir data/360_v2/bonsai --result_dir results/bonsai --ckpt path_to_ckpt.pt
```
推理命令传入`--ckpt`参数指定训练保存的模型，如`results/bonsai/ckpts/ckpt_29999_rank0.pt`，对输入数据集进行渲染与评估。数据集与评估模型的场景类别需要保持一致，推理和评估结果保存在`result_dir`目录下。如需保留训练时的评估结果，可用 `--result_dir` 指定其他输出目录。

**训练所有场景数据集：**

`train_all.sh`按脚本中指定顺序执行数据集中所有场景的训练和推理。
```
bash train_all.sh
```

### 参考评测结果
在 Mip-NeRF 360 数据集的 `garden` 场景训练 30,000 步后，加载 checkpoint，在 24 个留出视角上评测。

| 平台 | PSNR（dB） | SSIM | LPIPS |
| :--- | ---: | ---: | ---: |
| **Atlas A2** | 25.0456 | 0.7116 | 0.3017 |
| **Ascend 950DT** | 25.0492 | 0.7043 | 0.3002 |

## 目录结构介绍
```
3d_vision
├── gaussian_splatting
│  ├── datasets             # 数据集下载及解析模块
|  ├── gsplat               # gsplat框架提供的工具函数和分布式训练模块
|  ├── rasterization        # 算法主要实现
|     ├── config.py         # 模型训练、推理配置文件
|     ├── utils.py          # 渲染和模型训练相关工具函数
|     ├── runner.py         # 训练和推理引擎
|     ├── rasterizer.py     # 3dgs渲染流程实现，内部调用并串联各自定义算子
|  ├── README.md            # 项目说明
|  ├── requirements.txt     # 外部依赖
|  ├── train.py             # 训练和推理启动脚本
|  ├── train_all.sh         # 所有场景的训推拉起脚本
└── ...

```

## Citation
```
@article{kerbl3Dgaussians,
    author={Kerbl, Bernhard and Kopanas, Georgios and Leimk{\"u}hler, Thomas and Drettakis, George},
    title={3D Gaussian Splatting for Real-Time Radiance Field Rendering},
    journal={ACM Transactions on Graphics},
    number={4},
    volume={42},
    month={July},
    year= {2023},
    url={https://repo-sam.inria.fr/fungraph/3d-gaussian-splatting/}
}

@article{ye2025gsplat,
    title={gsplat: An open-source library for Gaussian splatting},
    author={Ye, Vickie and Li, Ruilong and Kerr, Justin and Turkulainen, Matias and Yi, Brent and Pan, Zhuoyang and Seiskari, Otto and Ye, Jianbo and Hu, Jeffrey and Tancik, Matthew and Angjoo Kanazawa},
    journal={Journal of Machine Learning Research},
    volume={26},
    number={34},
    pages={1--17},
    year={2025}
}
```
