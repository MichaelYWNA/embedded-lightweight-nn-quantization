"""FP32 单样本推理延迟测试（论文表 6 的口径）。

约束：
- 单线程 x86 CPU（torch.set_num_threads(1)）；
- 单样本前向（batch = 1）、inference_mode，不含反向与梯度开销；
- 先预热 LATENCY_WARMUP 次，排除算子初始化 / 内存分配开销；
- 计时 LATENCY_RUNS 次取中位数，作为该轮的单样本耗时（ms）；
- 上层（run_all.py）用交替轮次取中位数，抵消 CPU 频率漂移。
"""

import statistics
import time

import torch
import torch.nn as nn

import config
from data import make_split


def configure_threads() -> None:
    torch.set_num_threads(config.LATENCY_THREADS)
    try:
        torch.set_num_interop_threads(config.LATENCY_THREADS)
    except RuntimeError:
        # 进程内线程池已初始化时会抛错，忽略即可
        pass


def measure_latency_ms(model: nn.Module, sample: torch.Tensor = None) -> float:
    """返回单样本 FP32 前向耗时的中位数（毫秒）。"""
    if sample is None:
        sample = make_split(config.SEEDS[0]).x_test[:1]
    model.eval()
    sample = sample.to(config.DEVICE)

    with torch.inference_mode():
        for _ in range(config.LATENCY_WARMUP):
            model(sample)

        times = []
        for _ in range(config.LATENCY_RUNS):
            t0 = time.perf_counter()
            model(sample)
            times.append((time.perf_counter() - t0) * 1000.0)

    if config.LATENCY_STAT == "mean":
        return statistics.fmean(times)
    return statistics.median(times)
