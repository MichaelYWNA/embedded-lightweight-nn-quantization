"""统一训练与评估流程（论文 3.1 节：四个模型在统一训练条件下训练）。"""

import random

import numpy as np
import torch
import torch.nn as nn

import config
from data import Split
from models import build_model


def set_seed(seed: int) -> None:
    """固定 python / numpy / torch 随机源，保证三次划分结果可复现。"""
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)


@torch.no_grad()
def evaluate(model: nn.Module, x: torch.Tensor, y: torch.Tensor) -> float:
    """返回测试准确率（百分数）。"""
    model.eval()
    correct = 0
    for i in range(0, len(x), 256):
        logits = model(x[i:i + 256])
        correct += int((logits.argmax(1) == y[i:i + 256]).sum())
    return 100.0 * correct / len(x)


def train_model(model_name: str, split: Split, verbose: bool = False):
    """在给定划分上训练一个模型，返回 (model, history)。

    统一条件：Adam、lr=1e-3、batch=64、epoch 数相同、交叉熵损失。
    """
    set_seed(split.seed)
    model = build_model(model_name).to(config.DEVICE)
    loader = split.train_loader()
    criterion = nn.CrossEntropyLoss()
    optimizer = torch.optim.Adam(
        model.parameters(), lr=config.LR, weight_decay=config.WEIGHT_DECAY
    )
    scheduler = None
    if getattr(config, "LR_SCHEDULE", None) == "cosine":
        scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
            optimizer, T_max=config.EPOCHS, eta_min=config.LR * 0.02
        )

    history = []
    for epoch in range(1, config.EPOCHS + 1):
        model.train()
        total, seen = 0.0, 0
        for xb, yb in loader:
            optimizer.zero_grad(set_to_none=True)
            loss = criterion(model(xb), yb)
            loss.backward()
            optimizer.step()
            total += loss.item() * len(xb)
            seen += len(xb)
        if scheduler is not None:
            scheduler.step()
        if verbose and (epoch % 20 == 0 or epoch == 1):
            acc = evaluate(model, split.x_test, split.y_test)
            print(f"  [{model_name} seed={split.seed}] epoch {epoch:3d} "
                  f"loss={total / seen:.4f} test_acc={acc:.2f}%")
        history.append(total / seen)
    return model, history
