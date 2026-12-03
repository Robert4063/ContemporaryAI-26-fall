# 图像分类：实验结果复现

本分支通过加载六组冻结权重，重新计算 CIFAR-10 验证集、测试集的准确率和交叉熵 loss。复现入口为 `reproduce.py`，终端输出实际推理结果及核对状态。

提交的实验报告为根目录下的 [实验三报告.pdf](实验三报告.pdf)，共 5 页。

## 1. 获取代码和权重

安装 Git LFS 后执行：

```powershell
git lfs install
git clone --branch lab_3 --single-branch https://github.com/Robert4063/ContemporaryAI-26-fall.git
cd ContemporaryAI-26-fall
git lfs pull
```

六个 `.pt` 权重通过 Git LFS 管理，共约 500 MiB。`lab_3` 分支根目录直接包含本项目文件。

## 2. 安装运行环境

使用 Python 3.10，以下为 Windows PowerShell 命令：

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
python -m pip install torch==2.5.1 torchvision==0.20.1 --index-url https://download.pytorch.org/whl/cu118
python -m pip install -r requirements.txt
```

原实验采用 Python 3.10.22、PyTorch 2.5.1、torchvision 0.20.1、NumPy 2.0.1、CUDA 11.8 和 RTX 4060 Laptop 8GB。CPU 环境将 PyTorch 安装源替换为 `https://download.pytorch.org/whl/cpu`，运行时指定 `--device cpu`。

## 3. 下载 CIFAR-10

```powershell
python prepare_data.py
```

备用下载源：`python prepare_data.py --source zenodo`。两种来源均校验官方 MD5 `c58f30108f718f92721af3b95e74349a`，数据保存到 `data/`。

## 4. 复现六组结果

```powershell
python reproduce.py --device cuda
```

程序依次加载 A-F 的最佳权重，按原实验顺序评估 5,000 张验证图像及 10,000 张测试图像。所有推理使用 FP32，结果显示在终端。`Match=PASS` 表示准确率与保存值一致、loss 差值在 `1e-5` 内。

| 组别 | 模型与策略 | 最佳轮次 | 验证准确率 | 测试准确率 | 测试 loss |
| --- | --- | ---: | ---: | ---: | ---: |
| A | SmallCNN | 61 | 82.78% | 81.91% | 0.5548 |
| B | ResNet-18 | 61 | 82.28% | 81.29% | 0.6706 |
| C | ResNet-18 + 裁剪/翻转 | 100 | 87.78% | 87.18% | 0.3876 |
| D | ResNet-18 + 增强 + 余弦调度 | 98 | 95.26% | 94.60% | 0.2008 |
| E | SE-ResNet-18 + 增强 + 余弦调度 | 94 | 95.08% | 94.44% | 0.2132 |
| F | ImageNet 预训练 ViT-B/16 微调 | 8 | 98.18% | 97.90% | 0.0825 |

仅评估某些模型或某个数据集：

```powershell
python reproduce.py --experiments D E F --device cuda
python reproduce.py --experiments F --split test --device cuda
```

已有本地数据可用 `--data-dir <数据目录>` 指向包含 `cifar-10-batches-py/` 的目录。

## 5. 文件与实现

```text
.
├── 实验三报告.pdf                  # 五页正式实验报告
├── reproduce.py                    # 模型加载、FP32 推理、准确率/loss 核对
├── models.py                       # SmallCNN、CIFAR ResNet-18、SE、ViT 结构
├── dataset.py                      # 原始数据、固定验证索引、确定性预处理
├── prepare_data.py                 # CIFAR-10 下载与官方校验
├── requirements.txt                # 推理依赖
├── checkpoints/{A..F}.pt            # 六组冻结推理权重，Git LFS
└── results/
    ├── checkpoints.json            # 权重哈希、原始来源、最佳轮次
    ├── expected_metrics.json       # 原实验的准确率、loss、样本数
    └── validation_split.json       # 原验证集索引与数据标签指纹
```

验证集来自官方训练集的固定分层划分，每类 500 张；测试集使用官方全部 10,000 张。A-E 保持 32×32，按 mean=std=0.5 归一化；F 固定双线性缩放到 224×224，采用 ImageNet mean/std。批量分别为 128 和 16，预处理与原评估保持一致。

程序校验权重 SHA-256，并从模型的真实 logits 计算指标。A 统一 FP32 验证为 82.78%；F 使用已完成的 8 轮模型。参考指标保存在 `results/expected_metrics.json`。
