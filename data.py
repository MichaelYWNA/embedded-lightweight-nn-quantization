"""数据加载与划分（论文 3.1 节 Datasets）。

数据：scikit-learn 内置 load_digits，与 UCI "Optical Recognition of Handwritten
Digits" 同源；实际加载 1797 条 8x8 样本（0~9 十类），像素值 0~16。

处理：
1. 除以 16 归一化到 0~1；
2. 按 random_state = 11 / 22 / 33 做三次分层 8:2 划分；
3. 四个模型在三次划分上各自独立训练，结果汇总为 mean ± sample std。
"""

from dataclasses import dataclass

import numpy as np
import torch
from sklearn.datasets import load_digits
from sklearn.model_selection import train_test_split

import config


@dataclass
class Split:
    """一次划分产生的训练 / 测试集。"""
    seed: int
    x_train: torch.Tensor
    y_train: torch.Tensor
    x_test: torch.Tensor
    y_test: torch.Tensor

    def train_loader(self):
        ds = torch.utils.data.TensorDataset(self.x_train, self.y_train)
        return torch.utils.data.DataLoader(
            ds, batch_size=config.BATCH_SIZE, shuffle=True, drop_last=False
        )


def _to_tensor(x: np.ndarray, y: np.ndarray):
    # (N, 64) -> (N, 1, 8, 8)，供卷积网络直接使用
    xt = torch.from_numpy(x.astype(np.float32)).view(-1, 1, 8, 8)
    yt = torch.from_numpy(y.astype(np.int64))
    return xt, yt


def load_dataset():
    """返回归一化后的全量数据与标签。"""
    bunch = load_digits()
    x = bunch.data.astype(np.float32) / config.PIXEL_SCALE
    y = bunch.target.astype(np.int64)
    return x, y


def make_split(seed: int) -> Split:
    """按给定随机种子做一次分层 8:2 划分。"""
    x, y = load_dataset()
    x_tr, x_te, y_tr, y_te = train_test_split(
        x, y,
        test_size=config.TEST_RATIO,
        stratify=y,
        random_state=seed,
        shuffle=True,
    )
    xtr, ytr = _to_tensor(x_tr, y_tr)
    xte, yte = _to_tensor(x_te, y_te)
    return Split(seed=seed, x_train=xtr, y_train=ytr, x_test=xte, y_test=yte)


def dataset_summary() -> str:
    """打印数据集基本信息，便于在日志里核对论文 3.1 节的描述。"""
    x, y = load_dataset()
    return (
        f"dataset={config.DATA_NAME} samples={len(x)} shape={tuple(x.shape[1:])} "
        f"classes={len(np.unique(y))} pixel_range=[{x.min():.3f}, {x.max():.3f}]"
    )
