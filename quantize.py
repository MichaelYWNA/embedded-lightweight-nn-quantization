"""训练后权重量化 PTQ（论文 3.2 节第二段）。

规则（与论文描述对应）：
1. 只量化权重（卷积核与全连接权重），bias / BN 参数 / 激活保持 FP32；
2. 对称量化，scale = max|W| / qmax，INT8 -> qmax=127，INT4 -> qmax=7；
3. 量化后立即反量化（dequant = q * scale），仍以 FP32 前向，故不需要 QAT。

关于量化粒度（config.QUANT_GRANULARITY）：
- "per_channel"（默认，工程常用做法）：卷积 / 全连接按输出通道各取一个 scale，
  可显著抑制小模型的离群权重在 INT4 下造成的整层精度塌陷；
- "per_tensor"：整张权重张量共用一个 scale，对应论文正文的字面描述，
  在 INT4 下对 CompactDSCNN 更敏感（本仓库脚本可直接切换复现两种口径）。
"""

import copy

import torch
import torch.nn as nn

import config


def _qmax(bits: int) -> int:
    """对称量化的最大正整数码值：INT8 -> 127，INT4 -> 7。"""
    return 2 ** (bits - 1) - 1


@torch.no_grad()
def quantize_tensor(w: torch.Tensor, bits: int):
    """对单个权重张量做对称量化并立即反量化，返回 (dequant, scale, rel_err)。"""
    qmax = _qmax(bits)
    granularity = getattr(config, "QUANT_GRANULARITY", "per_channel")

    if granularity == "per_channel" and w.dim() >= 2:
        amax = w.abs().reshape(w.shape[0], -1).max(dim=1).values
        amax = amax.reshape(-1, *([1] * (w.dim() - 1)))
    else:
        amax = w.abs().max()

    if float(amax.max()) == 0.0:
        return w.clone(), torch.zeros_like(amax), 0.0

    scale = torch.where(amax > 0, amax / qmax, torch.ones_like(amax))
    q = torch.clamp(torch.round(w / scale), -qmax, qmax)
    dequant = q * scale
    rel_err = float((dequant - w).norm() / (w.norm() + 1e-12))
    return dequant, scale, rel_err


@torch.no_grad()
def quantize_model(model: nn.Module, bits: int):
    """返回量化后的模型副本（原模型不变），并给出整体相对权重量化误差。"""
    qmodel = copy.deepcopy(model)
    err_sq = 0.0
    base_sq = 0.0
    n_tensors = 0
    for m in qmodel.modules():
        if isinstance(m, (nn.Conv2d, nn.Linear)):
            dequant, _, _ = quantize_tensor(m.weight.data, bits)
            err_sq += float((dequant - m.weight.data).norm() ** 2)
            base_sq += float(m.weight.data.norm() ** 2)
            m.weight.data.copy_(dequant)
            n_tensors += 1
    rel = (err_sq ** 0.5) / (base_sq ** 0.5 + 1e-12)
    return qmodel, rel, n_tensors


def supported_bits() -> tuple:
    return tuple(config.QUANT_BITS)
