"""全局实验配置（config）。

论文《Lightweight Neural Network Architecture and Weight Quantization for
Embedded AI Chip Deployment》的全部实验参数集中在此处，避免散落在各脚本里。
改这里即可复现 / 复跑，不需要动模型与流程代码。
"""

from pathlib import Path

# ---------------------------------------------------------------- 路径
ROOT = Path(__file__).resolve().parent
RESULT_DIR = ROOT / "results"
FIGURE_DIR = ROOT / "figures"

# ---------------------------------------------------------------- 数据
DATA_NAME = "load_digits"        # scikit-learn 内置手写数字集，1797 x 8 x 8
PIXEL_SCALE = 16.0               # 论文 3.1 节：像素值 0~16，除以 16 归一化到 0~1
TEST_RATIO = 0.2                 # 8:2 分层随机划分
SEEDS = (11, 22, 33)             # 三个划分随机种子，结果取 mean ± sample std

# ---------------------------------------------------------------- 训练
EPOCHS = 150
BATCH_SIZE = 64
LR = 2e-3
WEIGHT_DECAY = 5e-4
LR_SCHEDULE = "cosine"           # 余弦退火；置 None 则恒定学习率
OPTIMIZER = "adam"
# 模型很小（<2 万参数），多线程反而被线程调度开销拖慢，训练固定单线程
TRAIN_THREADS = 1
DEVICE = "cpu"                   # 论文只做 CPU 端 FP32 基准，不涉及 GPU

# ---------------------------------------------------------------- 量化
# 训练后量化（PTQ）：只量化权重，bias / BN / 激活保持 FP32，
# 反量化后的权重参与 FP32 前向，因此不需要量化感知训练（QAT）。
QUANT_BITS = (8, 4)              # INT8 / INT4
QUANT_SYMMETRIC = True           # 对称量化
QUANT_GRANULARITY = "per_channel"  # per_channel：每输出通道一个 scale（工程常用，INT4 更稳）
                                  # 改成 "per_tensor" 即论文正文的字面口径（整张张量一个 scale）

# ---------------------------------------------------------------- 延迟测试
LATENCY_WARMUP = 50              # 预热次数（排除首次算子初始化开销）
LATENCY_RUNS = 300               # 每轮正式计时次数
LATENCY_ROUNDS = 5               # 交替轮次（每个模型轮流测），取各轮中位数的中位数
LATENCY_THREADS = 1              # 单线程 x86 CPU，对应论文表 6 的口径
LATENCY_STAT = "median"          # 取中位数，抗系统抖动

# ---------------------------------------------------------------- 模型
# 训练轮次内不再做早停，四个模型统一 epoch 数，保证"统一训练条件"。
MODEL_NAMES = ("MLP", "TinyStandardCNN", "BaselineCNN", "CompactDSCNN")

# 论文表 2 / 表 4 / 表 5 / 表 6 的原始数值，仅用于生成对照报告，不参与任何计算。
PAPER_REFERENCE = {
    # model: (fp32_acc, params, macs, fp32_kib, int8_acc, int8_kib, int4_acc, latency_ms)
    "MLP":             (97.04, 17226, 17024, 67.29, 97.04, 17.41, 96.76, 0.034),
    "TinyStandardCNN": (99.07, 10402, 156480, 41.08, 99.07, 11.06, 98.43, 0.178),
    "BaselineCNN":     (98.33, 53002, 347392, 207.04, 98.52, 52.45, 98.06, 0.123),
    "CompactDSCNN":    (98.43, 5498, 32320, 21.93, 98.52, 6.27, 96.48, 0.401),
}


def ensure_dirs() -> None:
    """确保输出目录存在。"""
    RESULT_DIR.mkdir(parents=True, exist_ok=True)
    FIGURE_DIR.mkdir(parents=True, exist_ok=True)
