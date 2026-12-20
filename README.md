# 嵌入式资源约束下的轻量神经网络与模拟权重量化

### Lightweight Neural Network Architecture and Simulated Weight Quantization under Embedded Resource Constraints

> 🌐 **项目展示页**：https://michaelywna.github.io/embedded-lightweight-nn-quantization/

> **一句话讲清这个项目**：我用一个只有 5,498 个参数、32,320 次乘加（MACs）的深度可分离卷积网络，在手写数字识别上做到 98.43% 的平均准确率；再把它的权重模拟量化到 INT8，准确率不降反升到 98.52%，而估算的参数存储只剩 **6.27 KiB**——比常规 CNN 基线的 FP32 存储小了约 **33 倍**。这个仓库就是这项工作的完整实验代码与数据。

这是 IEEE ICECAI 2026 论文 *Lightweight Neural Network Architecture and Simulated Weight Quantization Under Embedded Resource Constraints* 的实验仓库（[IEEE 论文页](https://doi.org/10.1109/ICECAI72248.2026.11809254)）。作者：Muchenang Wen、Linkai Liu（海南大学信息与通信工程学院）。

*In English: controlled PyTorch experiments comparing MLP, TinyStandardCNN, BaselineCNN, and CompactDSCNN on scikit-learn's `load_digits`, plus simulated INT8/INT4 post-training weight-only quantization — measuring accuracy, parameters, MACs, estimated parameter storage, and single-thread CPU FP32 latency, and asking what those numbers do and do not tell you about real embedded deployment.*

---

## 为什么做这个项目？

把神经网络塞进嵌入式设备，难的从来不只是“模型够不够小”。一块资源受限的板子同时被四件事卡住：**识别准确率、计算量、参数存储、实际推理延迟**，而这四件事之间没有简单的换算关系——参数少的模型不一定快，MACs 低的模型不一定省电，权重压到 4 bit 也不一定还能认对字。

所以这个项目不做一个“大而全”的模型，而是做一次**受控对照实验**：在完全相同的数据划分与训练条件下，把四种结构迥异的网络放在同一张桌子上，再对每个训练好的模型做 INT8 与 INT4 两种模拟权重量化，逐项量出它们在准确率、参数量、MACs、静态存储和 CPU 延迟上的真实位置。最后回答三个对嵌入式选型真正有用的问题：

1. **结构压缩能走多远？** 深度可分离卷积用多小的代价换来多大的计算与参数削减？
2. **权重能压到多低比特？** INT8 和 INT4 分别在哪里开始伤准确率，紧凑结构是不是更怕低比特？
3. **理论计算量能代表实际速度吗？** MACs 最少的 CNN，在通用 CPU 上跑得最快吗？（剧透：不是，这正是这个项目最有意思的发现之一。）

## 我做了什么？

### 四个模型，三条技术路线

| 模型 | 结构 | 它在对照中的角色 |
| --- | --- | --- |
| **MLP** | 全连接 64 → 128 → 64 → 10 | 非卷积基线：完全不利用图像的局部空间结构，看“不用卷积”能做到什么程度 |
| **TinyStandardCNN** | 窄通道 3×3 标准卷积（8 / 16 / 32 通道） | 轻量标准卷积组：只收窄通道、不换卷积形式，隔离出“变窄”的效果 |
| **BaselineCNN** | 常规宽度标准卷积（32 / 64 通道）+ 两层全连接 | 常规 CNN 基线：不做任何轻量化时，精度与开销的参照点 |
| **CompactDSCNN** | 8 通道 Stem + 两级深度可分离卷积（depthwise 3×3 + pointwise 1×1）+ 轻量分类头 | 主角：把“逐通道空间滤波”和“跨通道融合”拆开的深度可分离路线 |

CompactDSCNN 的设计想法很直白：标准卷积在每个输出通道上同时做空间滤波和通道混合，参数量随通道数平方增长；深度可分离卷积把这两件事拆成两步——先用 depthwise 卷积让每个通道各自看自己的 3×3 邻域，再用 1×1 pointwise 卷积做通道融合。跨通道的乘加被拆掉之后，参数和 MACs 一起大幅下降。

### 一套模拟权重量化

对每个训练好的 FP32 模型，我实现了**训练后、仅权重的对称量化**：卷积与全连接的权重按最大值映射到 INT8（码值上限 127）或 INT4（上限 7），量化后立即反量化回 FP32 再做前向推理；bias、BatchNorm 参数与激活值保持 FP32 不动。

这样做的目的很明确：它**模拟**的是“权重被离散化之后，准确率和静态存储会发生什么”，把权重离散化误差从激活量化、整数累加、硬件算子实现这些变量里隔离出来。它不是真正的整数推理——这一点我在论文和下文的“边界”一节里都写得很清楚。

### 一次完整的资源账本

每个模型 × 每种精度，我都记录了五笔账：

- **准确率**：3 个随机种子（11 / 22 / 33）分层划分下的平均值 ± 样本标准差；
- **参数量**：可学习参数个数；
- **MACs**：单样本推理的乘加次数，按每层输出尺寸、通道数、核尺寸与分组数逐层计算；
- **静态参数存储**：不只算量化后的权重载荷，还把未量化的 FP32 参数和量化 scale 一并计入，公式可追溯；
- **CPU 参考延迟**：通用 x86 CPU 单线程、FP32、单样本前向的平均时间（100 次预热 + 1000 次计时）。

## 用到了什么？

| 类别 | 具体工具与方法 |
| --- | --- |
| 深度学习框架 | PyTorch（论文实验为 2.10.0 CPU 版；仓库 `requirements.txt` 为 torch ≥ 2.0，CPU 即可、无需 CUDA） |
| 数据集 | scikit-learn 内置 `load_digits`：1,797 张 8×8 手写数字（源自 UCI Optical Recognition of Handwritten Digits），像素 0–16 除以 16 归一化到 [0, 1] |
| 数据划分 | 分层随机划分 80% 训练 / 20% 测试，种子 11、22、33，三次独立实验取 mean ± std |
| 模型结构 | MLP、窄通道标准 CNN、常规 CNN、深度可分离 CNN（depthwise + pointwise），ReLU 激活、最大池化降采样 |
| 训练 | Adam 优化器、十类交叉熵损失（论文口径：35 epochs、学习率 0.001、weight decay 0.0001、batch size 64） |
| 量化 | 训练后对称权重量化（PTQ, weight-only），INT8 / INT4，量化—反量化模拟；仓库脚本支持 per-channel 与 per-tensor 两种粒度切换 |
| 评估 | 准确率、参数量、逐层 MACs、含 scale 的静态存储估算、单线程 CPU FP32 延迟 |
| 数值与绘图 | NumPy、matplotlib（`make_figures.py` 生成论文图表） |
| 工程组织 | 配置集中在 `config.py`；`run_all.py` 一键跑完全部 12 组模型 × 种子实验；`examples/cpu-run/` 附有一次完整 CPU 运行的全部记录与对照表 |

## 结果：数字自己会说话

### 结构对照（FP32）

| 模型 | FP32 准确率 | 参数量 | MACs / 样本 | FP32 参数存储 |
| --- | ---: | ---: | ---: | ---: |
| MLP | 97.04% ± 0.70 | 17,226 | 17,024 | 67.29 KiB |
| TinyStandardCNN | **99.07% ± 0.42** | 10,402 | 156,480 | 41.08 KiB |
| BaselineCNN | 98.33% ± 0.48 | 53,002 | 347,392 | 207.04 KiB |
| **CompactDSCNN** | 98.43% ± 0.80 | **5,498** | **32,320** | **21.93 KiB** |

读这张表的方式：

- **BaselineCNN 把资源堆满了，却没有换来精度。** 它有 53,002 个参数、347,392 MACs，准确率 98.33%——还不如只有它约十分之一参数的 CompactDSCNN（98.43%）。在这个任务尺度上，宽度不是瓶颈。
- **CompactDSCNN 对 BaselineCNN 是全面压缩**：参数量减少 **89.63%**，MACs 减少 **90.70%**，准确率还略高 0.10 个百分点。
- **和精度最高的 TinyStandardCNN 比，是一笔划算的交换**：准确率让出 0.64 个百分点（99.07% → 98.43%），换来参数量减少 47.15%、MACs 减少 79.35%。要注意两者通道组织与层级配置并不完全同构，这个差值是整套轻量拓扑的综合效果，不能全部归因于深度可分离卷积这一个因素——论文里对此有明确说明。

### 量化对照（模拟 INT8 / INT4，仅权重）

| 模型 | FP32 | INT8 权重 | INT4 权重 | INT8 估算参数存储 |
| --- | ---: | ---: | ---: | ---: |
| MLP | 97.04% | 97.04% | 96.76% | 17.41 KiB |
| TinyStandardCNN | 99.07% | 99.07% | 98.43% | 11.06 KiB |
| BaselineCNN | 98.33% | 98.52% | 98.06% | 52.45 KiB |
| **CompactDSCNN** | 98.43% | **98.52%** | 96.48% | **6.27 KiB** |

- **INT8 几乎免费。** 四个模型在模拟 INT8 权重下准确率与 FP32 基本持平，BaselineCNN 与 CompactDSCNN 甚至都来到 98.52%。但两者的代价天差地别：BaselineCNN 的估算存储是 CompactDSCNN 的约 8.37 倍，MACs 是约 10.75 倍。**结构压缩和比特压缩叠加起来**，CompactDSCNN 的 INT8 存储只有 6.27 KiB，相比 BaselineCNN 的 FP32 存储 207.04 KiB 缩小约 97%——小到完全有机会整份驻留在片上存储里，权重搬运的频率和能耗都会随之下降。
- **INT4 开始收税，而且紧凑结构交得更多。** CompactDSCNN 从 98.52%（INT8）跌到 96.48%（INT4），掉了 2.04 个百分点；TinyStandardCNN 只从 99.07% 跌到 98.43%。参数越少、每个权重承担的信息越密，低比特离散化的相对扰动就越大——**越是被结构压缩过的模型，越要小心地对待进一步的比特压缩。**

### 最反直觉的一组数：MACs 最少，跑得最慢

| 模型 | MACs / 样本 | 单线程 CPU FP32 延迟 |
| --- | ---: | ---: |
| MLP | 17,024 | 0.034 ms |
| TinyStandardCNN | 156,480 | 0.178 ms |
| BaselineCNN | 347,392 | 0.123 ms |
| CompactDSCNN | 32,320 | **0.401 ms** |

CompactDSCNN 的 MACs 只有 BaselineCNN 的约十一分之一，在通用 x86 CPU 上却慢了约 3.3 倍。原因不在数学，在执行：depthwise 卷积的分组计算数据复用率低、访存模式不友好，通用后端对它的优化远不如对稠密标准卷积成熟。**理论计算量不是实际延迟的替身**——这正是 MCUNetV2、MobileNetV4、MicroNAS 等工作反复强调的：选型必须把算子在目标硬件上的执行特性一起算进来。这个小实验用一组很干净的数据把这件事量了出来。

## 结论

1. 在这个小规模分类任务上，**CompactDSCNN + 模拟 INT8 仅权重量化**是精度、参数量与静态存储之间最均衡的组合：98.52% 准确率、5,498 个参数、32,320 MACs、6.27 KiB 估算存储。
2. **INT8 权重离散化对这四种结构都相当友好；INT4 则明显更伤紧凑结构**，低比特压缩的预算要按结构分别评估，不能一刀切。
3. **MACs 不能直接换算成延迟。** 真正的嵌入式部署还要在目标硬件上实测延迟、运行时内存与能耗，并处理激活量化、整数累加与算子融合。

## 诚实的边界（这个项目没有声称什么）

- 这是**模拟**权重量化：权重被量化后反量化回 FP32 前向，没有激活量化、整数累加与重定标，因此 INT8/INT4 的结果反映的是权重离散化敏感度与静态存储变化，**不是**真实整数推理的精度与速度。
- `load_digits` 只有 1,797 张 8×8 小图，适合在统一条件下比较结构与量化配置；结论的适用范围就是这个实验设置，不外推到 CIFAR-10 / ImageNet 这类复杂视觉任务。
- 延迟数字来自通用 x86 CPU 的 FP32 参考测试，不是任何一块嵌入式板子的实测；它用来说明“MACs ≠ 延迟”，不用来预测目标硬件表现。
- 静态存储估算包含量化权重载荷、未量化 FP32 参数与量化 scale；模型文件元数据、对齐填充、激活峰值与算子工作区属于运行时存储，不在表内。
- 仓库脚本的默认配置与论文正文口径有几处已知差异（训练轮次、量化粒度等），逐项对照写在 [docs/paper-comparison.md](docs/paper-comparison.md)，复现时请先看这一页。

## 仓库里有什么

```
├── models.py        # 四个模型的结构定义（MLP / TinyStandardCNN / BaselineCNN / CompactDSCNN）
├── quantize.py      # 训练后对称权重量化（INT8 / INT4，per-channel / per-tensor 可切换）
├── data.py          # load_digits 加载、归一化与分层划分
├── train_eval.py    # 统一训练与评估流程
├── metrics.py       # 参数量、MACs、静态存储等指标计算
├── benchmark.py     # 单线程 CPU 延迟基准
├── config.py        # 全部实验参数集中配置（种子、训练、量化、延迟口径）
├── run_all.py       # 一键运行全部 12 组模型 × 种子实验
├── make_figures.py  # 生成论文图表
├── docs/            # 论文引用与结论、架构图、量化说明、脚本与论文口径对照、复现指南
└── examples/cpu-run/  # 一次完整 CPU 运行的 12 条记录与生成的对照表
```

## 怎么跑

```bash
python -m pip install -r requirements.txt   # CPU 环境即可，无需 CUDA
python run_all.py                            # 全部模型 × 种子实验
python make_figures.py                       # 生成图表
```

环境搭建与一轮快速自检见 [实验指南](docs/reproduce.md)；[example CPU run](examples/cpu-run/) 里有全部 12 条模型/种子记录和生成的对照表，可以先对照着看。

## 文档

- [论文引用与主要结论](docs/paper.md)
- [模型架构与结构图](docs/architecture.md)
- [模拟权重量化说明](docs/quantization.md)
- [脚本默认配置与论文正文的差异对照](docs/paper-comparison.md)
- [复现指南](docs/reproduce.md)

## 引用

如果这个仓库对你的工作有帮助，欢迎引用论文：

> M. Wen and L. Liu, "Lightweight Neural Network Architecture and Simulated Weight Quantization Under Embedded Resource Constraints," IEEE ICECAI 2026. DOI: [10.1109/ICECAI72248.2026.11809254](https://doi.org/10.1109/ICECAI72248.2026.11809254)

仓库根目录的 `CITATION.cff` 里有机器可读的引用信息。

## Archive 说明

仓库中 2026 年 6 月至 10 月的 22 个按周提交日期，是整理已有材料时赋予的回溯标签，用于记录这批材料归档的先后顺序。
