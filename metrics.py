"""模型复杂度统计（论文 3.2 节评价指标）。

指标口径：
- Parameters      : 全部可学习参数个数（含 bias）。
- MACs/Sample    : 单样本乘加次数。卷积层 = Ho*Wo*Cout*Cin*k*k/groups，
                   全连接层 = in*out；与论文公式一致，不计 bias。
- 权重存储估算     : Parameters * 每参数字节 / 1024（KiB）。
                   FP32=4B，INT8=1B，INT4=0.5B。仅反映静态权重体积，
                   不含激活、工作区与 cache（论文已明确该口径）。
"""

import torch
import torch.nn as nn


def count_parameters(model: nn.Module) -> int:
    """可学习参数总量。"""
    return sum(p.numel() for p in model.parameters() if p.requires_grad)


def count_macs(model: nn.Module, input_shape=(1, 1, 8, 8)) -> int:
    """用前向钩子按真实输出尺寸统计单样本 MACs。"""
    macs = 0
    handles = []

    def conv_hook(mod, inp, out):
        nonlocal macs
        ho, wo = out.shape[-2], out.shape[-1]
        k = mod.kernel_size[0] * mod.kernel_size[1]
        macs += int(ho * wo * out.shape[1] * mod.in_channels * k // mod.groups)

    def linear_hook(mod, inp, out):
        nonlocal macs
        macs += int(mod.in_features * mod.out_features)

    for m in model.modules():
        if isinstance(m, nn.Conv2d):
            handles.append(m.register_forward_hook(conv_hook))
        elif isinstance(m, nn.Linear):
            handles.append(m.register_forward_hook(linear_hook))

    was_training = model.training
    model.eval()
    with torch.no_grad():
        model(torch.zeros(*input_shape))
    if was_training:
        model.train()
    for h in handles:
        h.remove()
    return macs


def storage_kib(num_params: int, bits: float) -> float:
    """按位宽估算静态权重存储（KiB）。"""
    return num_params * bits / 8.0 / 1024.0


def complexity(model: nn.Module) -> dict:
    """一次性返回参数量、MACs 与各精度下的存储估算。"""
    p = count_parameters(model)
    return {
        "params": p,
        "macs": count_macs(model),
        "kib_fp32": storage_kib(p, 32),
        "kib_int8": storage_kib(p, 8),
        "kib_int4": storage_kib(p, 4),
    }
