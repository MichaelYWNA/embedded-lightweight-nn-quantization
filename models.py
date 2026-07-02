"""四个对比模型的结构定义（论文 3.2 节 Research Methods）。

四类模型覆盖三条技术路线：全连接、标准卷积、深度可分离卷积。

MLP              64 -> 128 -> 64 -> 10
TinyStandardCNN  窄通道 3x3 标准卷积（8 / 16 通道）
BaselineCNN      常规宽度标准卷积（32 / 64 通道）
CompactDSCNN     8 通道 Stem + 两级 depthwise(3x3) + pointwise(1x1)

说明：为与论文表 2 的参数量口径一致，这里不引入 BatchNorm（BN 会额外引入
2C 个仿射参数，使参数量偏离表中数值）。如需开启 BN，把 USE_BN 置 True 即可，
量化环节已默认把 BN 参数保留为 FP32。
"""

import torch
import torch.nn as nn

USE_BN = False


def _conv(cin, cout, k=3, groups=1, pad=None):
    """标准卷积（默认 same padding，groups>1 即 depthwise）。"""
    if pad is None:
        pad = k // 2
    conv = nn.Conv2d(cin, cout, k, stride=1, padding=pad, groups=groups, bias=not USE_BN)
    if not USE_BN:
        return conv
    return nn.Sequential(conv, nn.BatchNorm2d(cout))


class MLP(nn.Module):
    """全连接低计算量基线：无卷积，不利用局部空间结构。"""

    def __init__(self, num_classes=10):
        super().__init__()
        self.features = nn.Sequential(
            nn.Flatten(),
            nn.Linear(64, 128), nn.ReLU(inplace=True),
            nn.Linear(128, 64), nn.ReLU(inplace=True),
        )
        self.classifier = nn.Linear(64, num_classes)

    def forward(self, x):
        return self.classifier(self.features(x))


class TinyStandardCNN(nn.Module):
    """轻量化标准卷积对比组：窄通道（8/16/32）3x3 标准卷积。

    前两层卷积保持 8x8 全分辨率（VGG 式卷积块），再逐级池化；
    与 BaselineCNN 的差别只在通道宽度与层数，不引入 depthwise 结构。
    """

    def __init__(self, num_classes=10):
        super().__init__()
        self.features = nn.Sequential(
            _conv(1, 8, 3), nn.ReLU(inplace=True),                     # 8x8x8
            _conv(8, 16, 3), nn.ReLU(inplace=True), nn.MaxPool2d(2),    # 8x8x16 -> 4x4
            _conv(16, 32, 3), nn.ReLU(inplace=True), nn.MaxPool2d(2),   # 4x4x32 -> 2x2
            nn.Flatten(),
            nn.Linear(32 * 2 * 2, 32), nn.ReLU(inplace=True),
        )
        self.classifier = nn.Linear(32, num_classes)

    def forward(self, x):
        return self.classifier(self.features(x))


class BaselineCNN(nn.Module):
    """常规宽度 CNN 基线：两层 32 / 64 通道标准卷积 + 两层全连接。"""

    def __init__(self, num_classes=10):
        super().__init__()
        self.features = nn.Sequential(
            _conv(1, 32, 3), nn.ReLU(inplace=True), nn.MaxPool2d(2),   # 8x8 -> 4x4
            _conv(32, 64, 3), nn.ReLU(inplace=True), nn.MaxPool2d(2),  # 4x4 -> 2x2
            nn.Flatten(),
            nn.Linear(64 * 2 * 2, 128), nn.ReLU(inplace=True),
        )
        self.classifier = nn.Linear(128, num_classes)

    def forward(self, x):
        return self.classifier(self.features(x))


class _DSBlock(nn.Module):
    """深度可分离卷积块：depthwise 3x3（逐通道空间滤波）+ pointwise 1x1（通道融合）。"""

    def __init__(self, cin, cout):
        super().__init__()
        self.dw = _conv(cin, cin, 3, groups=cin)   # 参数量 9C，跨通道乘加被拆掉
        self.pw = _conv(cin, cout, 1)              # 参数量 C * C_out，负责通道融合
        self.act = nn.ReLU(inplace=True)

    def forward(self, x):
        return self.act(self.pw(self.act(self.dw(x))))


class CompactDSCNN(nn.Module):
    """轻量化深度可分离卷积：8 通道 Stem + 两级 DW/PW + 轻量分类头。"""

    def __init__(self, num_classes=10):
        super().__init__()
        self.stem = nn.Sequential(_conv(1, 8, 3), nn.ReLU(inplace=True))    # 8x8x8
        self.level1 = nn.Sequential(_DSBlock(8, 16), nn.MaxPool2d(2))       # 4x4x16
        self.level2 = nn.Sequential(_DSBlock(16, 32), nn.MaxPool2d(2))      # 2x2x32
        self.head = nn.Sequential(
            nn.Flatten(),
            nn.Linear(32 * 2 * 2, 32), nn.ReLU(inplace=True),
            nn.Linear(32, num_classes),
        )

    def forward(self, x):
        return self.head(self.level2(self.level1(self.stem(x))))


MODEL_ZOO = {
    "MLP": MLP,
    "TinyStandardCNN": TinyStandardCNN,
    "BaselineCNN": BaselineCNN,
    "CompactDSCNN": CompactDSCNN,
}


def build_model(name: str) -> nn.Module:
    """按名称构建模型（权重初始化受全局随机种子控制，保证可复现）。"""
    if name not in MODEL_ZOO:
        raise KeyError(f"unknown model: {name}, choose from {list(MODEL_ZOO)}")
    model = MODEL_ZOO[name]()
    _init_weights(model)
    return model


def _init_weights(model: nn.Module) -> None:
    for m in model.modules():
        if isinstance(m, nn.Conv2d):
            nn.init.kaiming_normal_(m.weight, mode="fan_out", nonlinearity="relu")
            if m.bias is not None:
                nn.init.zeros_(m.bias)
        elif isinstance(m, nn.Linear):
            nn.init.kaiming_normal_(m.weight, mode="fan_out", nonlinearity="relu")
            if m.bias is not None:
                nn.init.zeros_(m.bias)
        elif isinstance(m, nn.BatchNorm2d):
            nn.init.ones_(m.weight)
            nn.init.zeros_(m.bias)


def layer_table(name: str):
    """输出逐层规格，用于论文图 2「网络层数对比」和交付说明。"""
    rows = []
    x = torch.zeros(1, 1, 8, 8)
    model = build_model(name).eval()
    hooks = []
    for layer_name, module in model.named_modules():
        if isinstance(module, (nn.Conv2d, nn.Linear)):
            def hook(mod, inp, out, ln=layer_name):
                in_shape = tuple(inp[0].shape[1:])
                out_shape = tuple(out.shape[1:])
                if isinstance(mod, nn.Conv2d):
                    kind = "DWConv" if mod.groups > 1 else ("PWConv" if mod.kernel_size[0] == 1 else "Conv")
                    spec = f"k{mod.kernel_size[0]} s{mod.stride[0]} c{mod.out_channels}"
                else:
                    kind, spec = "Linear", f"out{mod.out_features}"
                rows.append((ln, kind, spec, in_shape, out_shape, mod.weight.numel() + (mod.bias.numel() if mod.bias is not None else 0)))
            hooks.append(module.register_forward_hook(hook))
    with torch.no_grad():
        model(x)
    for h in hooks:
        h.remove()
    return rows
