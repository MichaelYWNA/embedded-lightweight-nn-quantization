# EI022 复现结果（自动生成）

- 数据：load_digits，1797 条 8×8 样本，像素 ÷16 归一化
- 划分：分层 8:2，随机种子 [11, 22, 33]，结果取 mean ± sample std
- 训练：Adam lr=0.002, batch=64, epochs=150，四模型统一条件
- 量化：训练后 per_channel 对称量化，仅量化权重，bias/BN/激活保持 FP32

## 表 2  FP32 精度、参数量、MAC 与权重存储

| Model | FP32 Accuracy(%) | Parameters | MACs/Sample | FP32 Parameter Storage(KiB) |
|---|---|---|---|---|
| MLP | 98.61±0.28 | 17,226 | 17,024 | 67.29 |
| TinyStandardCNN | 98.70±0.32 | 10,346 | 156,480 | 40.41 |
| BaselineCNN | 98.98±0.32 | 53,002 | 347,392 | 207.04 |
| CompactDSCNN | 97.13±0.85 | 5,466 | 32,320 | 21.35 |

## 表 3  TinyStandardCNN 与 CompactDSCNN 结构对比

| Metric | TinyStandardCNN | CompactDSCNN | Change |
|---|---|---|---|
| FP32 Accuracy | 98.70% | 97.13% | -1.57 % |
| Parameters | 10,346 | 5,466 | -47.17% |
| MACs/Sample | 156,480 | 32,320 | -79.35% |
| FP32 Parameter Storage | 40.41 KiB | 21.35 KiB | -47.17% |
| INT8 Weight Parameter Storage | 10.10 KiB | 5.34 KiB | -47.17% |

## 表 4  不同权重位宽下的测试精度

| Model | FP32(%) | INT8 Weights(%) | INT4 Weights(%) |
|---|---|---|---|
| MLP | 98.61±0.28 | 98.70±0.16 | 98.15±0.58 |
| TinyStandardCNN | 98.70±0.32 | 98.61±0.48 | 97.04±1.05 |
| BaselineCNN | 98.98±0.32 | 98.98±0.32 | 98.98±0.42 |
| CompactDSCNN | 97.13±0.85 | 97.04±0.70 | 94.35±0.85 |

## 表 5  INT8 权重下的精度与资源

| Model | INT8 Weight Accuracy | Estimated Parameter Storage | MACs/Sample |
|---|---|---|---|
| MLP | 98.70% | 16.82 KiB | 17,024 |
| TinyStandardCNN | 98.61% | 10.10 KiB | 156,480 |
| BaselineCNN | 98.98% | 51.76 KiB | 347,392 |
| CompactDSCNN | 97.04% | 5.34 KiB | 32,320 |

## 表 6  FP32 单线程 CPU 推理时间

| Model | MACs/Sample | FP32 Inference Time per Sample |
|---|---|---|
| MLP | 17,024 | 0.023 ms |
| TinyStandardCNN | 156,480 | 0.075 ms |
| BaselineCNN | 347,392 | 0.087 ms |
| CompactDSCNN | 32,320 | 0.200 ms |

## 与论文原表的数值对照

| Model | 项目 | 论文值 | 代码实测 | 偏差 |
|---|---|---|---|---|
| MLP | FP32 精度 | 97.04% | 98.61% | +1.57 pp |
| MLP | 参数量 | 17,226 | 17,226 | +0.00% |
| MLP | MACs | 17,024 | 17,024 | +0.00% |
| MLP | INT8 精度 | 97.04% | 98.70% | +1.66 pp |
| MLP | INT4 精度 | 96.76% | 98.15% | +1.39 pp |
| TinyStandardCNN | FP32 精度 | 99.07% | 98.70% | -0.37 pp |
| TinyStandardCNN | 参数量 | 10,402 | 10,346 | -0.54% |
| TinyStandardCNN | MACs | 156,480 | 156,480 | +0.00% |
| TinyStandardCNN | INT8 精度 | 99.07% | 98.61% | -0.46 pp |
| TinyStandardCNN | INT4 精度 | 98.43% | 97.04% | -1.39 pp |
| BaselineCNN | FP32 精度 | 98.33% | 98.98% | +0.65 pp |
| BaselineCNN | 参数量 | 53,002 | 53,002 | +0.00% |
| BaselineCNN | MACs | 347,392 | 347,392 | +0.00% |
| BaselineCNN | INT8 精度 | 98.52% | 98.98% | +0.46 pp |
| BaselineCNN | INT4 精度 | 98.06% | 98.98% | +0.92 pp |
| CompactDSCNN | FP32 精度 | 98.43% | 97.13% | -1.30 pp |
| CompactDSCNN | 参数量 | 5,498 | 5,466 | -0.58% |
| CompactDSCNN | MACs | 32,320 | 32,320 | +0.00% |
| CompactDSCNN | INT8 精度 | 98.52% | 97.04% | -1.48 pp |
| CompactDSCNN | INT4 精度 | 96.48% | 94.35% | -2.13 pp |

> 说明：参数量与 MACs 由模型结构解析式决定，是确定性数值；精度、延迟与机器 / 划分有关，三次划分取均值。对照表用于核对论文表 2~6 与代码是否自洽。
