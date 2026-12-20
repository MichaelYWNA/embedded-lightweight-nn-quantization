# Lightweight Neural Network Architecture and Simulated Weight Quantization under Embedded Resource Constraints

> 项目展示页：https://michaelywna.github.io/embedded-lightweight-nn-quantization/

本仓库为 IEEE ICECAI 2026 论文 *Lightweight Neural Network Architecture and Simulated Weight Quantization Under Embedded Resource Constraints* 的实验代码。作者：Muchenang Wen、Linkai Liu（海南大学信息与通信工程学院）。论文 DOI：[10.1109/ICECAI72248.2026.11809254](https://doi.org/10.1109/ICECAI72248.2026.11809254)。

## 概述

本研究在嵌入式资源约束下比较四种手写数字分类网络结构，并评估模拟 INT8 / INT4 仅权重量化对准确率与参数存储的影响。数据集为 scikit-learn 的 `load_digits`（1,797 个 8×8 样本，像素归一化至 [0, 1]），采用 80/20 分层划分，随机种子 11、22、33，结果报告平均值与样本标准差。评估指标包括分类准确率、参数量、MACs、估算参数存储及单线程 CPU FP32 延迟。

四种模型分别为：

- **MLP**：全连接网络，64 → 128 → 64 → 10；
- **TinyStandardCNN**：窄通道 3×3 标准卷积网络（8 / 16 / 32 通道）；
- **BaselineCNN**：常规宽度标准卷积网络（32 / 64 通道）；
- **CompactDSCNN**：8 通道 Stem 与两级深度可分离卷积（depthwise 3×3 + pointwise 1×1）组成的轻量网络。

量化方法为训练后对称仅权重量化：卷积与全连接权重映射至 INT8 或 INT4 后反量化为 FP32 进行推理，bias、BatchNorm 参数与激活保持 FP32。该方法为模拟量化，用于评估权重离散化对准确率与静态存储的影响，不等同于真实整数推理。

## 主要结果

| 模型 | FP32 准确率 | 参数量 | MACs/样本 | FP32 存储 | INT8 准确率 | INT8 存储 | INT4 准确率 | CPU 延迟 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| MLP | 97.04% ± 0.70 | 17,226 | 17,024 | 67.29 KiB | 97.04% | 17.41 KiB | 96.76% | 0.034 ms |
| TinyStandardCNN | 99.07% ± 0.42 | 10,402 | 156,480 | 41.08 KiB | 99.07% | 11.06 KiB | 98.43% | 0.178 ms |
| BaselineCNN | 98.33% ± 0.48 | 53,002 | 347,392 | 207.04 KiB | 98.52% | 52.45 KiB | 98.06% | 0.123 ms |
| CompactDSCNN | 98.43% ± 0.80 | 5,498 | 32,320 | 21.93 KiB | 98.52% | 6.27 KiB | 96.48% | 0.401 ms |

CompactDSCNN 相对 BaselineCNN，参数量减少 89.63%，MACs 减少 90.70%，FP32 准确率由 98.33% 提升至 98.43%。模拟 INT8 量化后，CompactDSCNN 准确率为 98.52%，估算参数存储为 6.27 KiB；模拟 INT4 量化后准确率降至 96.48%，表明紧凑结构对低比特权重离散化更为敏感。

延迟测试在通用 x86 CPU 单线程 FP32 条件下进行。CompactDSCNN 的 MACs 最少，但延迟最高（0.401 ms），高于 BaselineCNN（0.123 ms）。该结果表明，理论计算量与实际延迟之间不存在固定线性关系，算子实现与数据访问方式对执行效率有显著影响。

## 模型结构

CompactDSCNN 的核心为深度可分离卷积块，由逐通道 3×3 卷积与 1×1 卷积组成（`models.py`）：

```python
class _DSBlock(nn.Module):
    """深度可分离卷积块：depthwise 3x3 + pointwise 1x1。"""

    def __init__(self, cin, cout):
        super().__init__()
        self.dw = _conv(cin, cin, 3, groups=cin)   # 逐通道空间滤波
        self.pw = _conv(cin, cout, 1)              # 通道融合
        self.act = nn.ReLU(inplace=True)

    def forward(self, x):
        return self.act(self.pw(self.act(self.dw(x))))


class CompactDSCNN(nn.Module):
    def __init__(self, num_classes=10):
        super().__init__()
        self.stem = nn.Sequential(_conv(1, 8, 3), nn.ReLU(inplace=True))
        self.level1 = nn.Sequential(_DSBlock(8, 16), nn.MaxPool2d(2))
        self.level2 = nn.Sequential(_DSBlock(16, 32), nn.MaxPool2d(2))
        self.head = nn.Sequential(
            nn.Flatten(),
            nn.Linear(32 * 2 * 2, 32), nn.ReLU(inplace=True),
            nn.Linear(32, num_classes),
        )
```

## 量化实现

对称权重量化的核心计算如下（`quantize.py`，`qmax` 在 INT8 时为 127、INT4 时为 7）：

```python
scale = amax / qmax                          # amax 为权重最大绝对值
q = torch.clamp(torch.round(w / scale), -qmax, qmax)
dequant = q * scale                          # 反量化后以 FP32 前向
```

仓库脚本支持 per-channel 与 per-tensor 两种量化粒度，可在 `config.py` 中切换。脚本默认参数与论文正文的差异见 [docs/paper-comparison.md](docs/paper-comparison.md)。

## 运行

环境要求：Python、PyTorch（≥ 2.0，CPU 即可）、NumPy、scikit-learn、matplotlib。

```bash
python -m pip install -r requirements.txt
python run_all.py        # 运行全部 4 个模型 × 3 个随机种子实验
python make_figures.py   # 生成图表
```

复现说明见 [docs/reproduce.md](docs/reproduce.md)，一次完整 CPU 运行的记录与对照表见 [examples/cpu-run/](examples/cpu-run/)。

## 仓库结构

```
├── models.py        # 四种模型结构定义
├── quantize.py      # 模拟 INT8 / INT4 权重量化
├── data.py          # 数据加载与划分
├── train_eval.py    # 训练与评估
├── metrics.py       # 参数量、MACs 与存储估算
├── benchmark.py     # CPU 延迟测试
├── config.py        # 实验参数配置
├── run_all.py       # 全部实验入口
├── make_figures.py  # 图表生成
├── docs/            # 架构、量化、复现与对照说明
└── examples/cpu-run/  # 示例运行记录
```

## 文档

- [论文引用与主要结论](docs/paper.md)
- [模型架构](docs/architecture.md)
- [模拟权重量化](docs/quantization.md)
- [脚本默认参数与论文的差异](docs/paper-comparison.md)
- [复现指南](docs/reproduce.md)

## 引用

```bibtex
@inproceedings{wen2026lightweight,
  title     = {Lightweight Neural Network Architecture and Simulated Weight Quantization
               Under Embedded Resource Constraints},
  author    = {Wen, Muchenang and Liu, Linkai},
  booktitle = {IEEE ICECAI 2026},
  doi       = {10.1109/ICECAI72248.2026.11809254}
}
```

注：仓库中 2026 年 6 月至 10 月的 22 个按周提交日期为整理材料时赋予的回溯标签，用于记录归档顺序。
