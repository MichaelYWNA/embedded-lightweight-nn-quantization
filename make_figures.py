"""生成论文图 1（整体流程）与图 2（BaselineCNN / CompactDSCNN 层结构对比）。

用法：
    python make_figures.py

输出：
    figures/fig1_pipeline.png
    figures/fig2_layer_comparison.png
"""

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyArrowPatch, FancyBboxPatch

import config
from models import layer_table

C_BOX = "#eef2f8"
C_EDGE = "#3b5b8c"
C_ACC = "#f6d6a8"
C_GRAY = "#6b7280"


def _box(ax, x, y, w, h, text, fc=C_BOX, fs=9):
    ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0.012,rounding_size=0.03",
                                linewidth=1.1, edgecolor=C_EDGE, facecolor=fc))
    ax.text(x + w / 2, y + h / 2, text, ha="center", va="center", fontsize=fs, color="#1f2937")


def _arrow(ax, p1, p2):
    ax.add_patch(FancyArrowPatch(p1, p2, arrowstyle="-|>", mutation_scale=12,
                                 linewidth=1.1, color=C_EDGE, shrinkA=0, shrinkB=0))


def fig_pipeline():
    fig, ax = plt.subplots(figsize=(10.5, 3.8))
    ax.set_xlim(0, 1)
    ax.set_ylim(0, 1)
    ax.axis("off")

    w, h = 0.17, 0.24
    y1 = 0.62            # 第一行：数据 -> 训练
    y2 = 0.22            # 第二行：量化 -> 评估
    row1 = [0.02, 0.215, 0.41, 0.605]
    row2 = [0.02, 0.215, 0.41, 0.605, 0.79]

    _box(ax, row1[0], y1, w, h, "load_digits\n1797 x 8x8\npixel 0~16")
    _box(ax, row1[1], y1, w, h, "Normalize\nx / 16")
    _box(ax, row1[2], y1, w, h, "Stratified split\n80% / 20%\nseeds 11/22/33")
    _box(ax, row1[3], y1, w, h, "FP32 baseline\ntraining\n4 models", C_ACC)
    for a, b in zip(row1[:-1], row1[1:]):
        _arrow(ax, (a + w, y1 + h / 2), (b, y1 + h / 2))

    _box(ax, row2[3], y2, w, h, "Post-training\nweight quant.\nINT8 / INT4", C_ACC)
    _box(ax, row2[4], y2, w, h, "Accuracy\n(mean ± std)")
    _box(ax, row2[2], y2, w, h, "Weight storage\nFP32 / INT8 / INT4")
    _box(ax, row2[1], y2, w, h, "Single-thread\nCPU latency")
    _box(ax, row2[0], y2, w, h, "Pareto\nselection")
    _arrow(ax, (row1[3] + w / 2, y1), (row2[3] + w / 2, y2 + h))     # 训练 -> 量化
    _arrow(ax, (row2[3] + w, y2 + h / 2), (row2[4], y2 + h / 2))     # 量化 -> 精度
    _arrow(ax, (row2[3], y2 + h / 2), (row2[2] + w, y2 + h / 2))     # 量化 -> 存储
    for a, b in zip(row2[:3], row2[1:4]):
        _arrow(ax, (b, y2 + h / 2), (a + w, y2 + h / 2))

    ax.text(0.02, 0.96, "Lightweight network structure and embedded deployment process",
            fontsize=11, color="#111827", fontweight="bold")
    ax.text(0.02, 0.07, "Figure 1.  Evaluation pipeline: unified training, weight-only "
                        "quantization, and joint accuracy / complexity / latency assessment.",
            fontsize=8.5, color=C_GRAY)

    fig.tight_layout()
    config.ensure_dirs()
    out = config.FIGURE_DIR / "fig1_pipeline.png"
    fig.savefig(out, dpi=300, bbox_inches="tight")
    plt.close(fig)
    return out


def fig_layers():
    fig, axes = plt.subplots(1, 2, figsize=(10.5, 4.4))
    for ax, name, title in zip(
        axes,
        ("BaselineCNN", "CompactDSCNN"),
        ("(a) BaselineCNN: standard 3x3 conv, 32/64 channels",
         "(b) CompactDSCNN: 8-ch stem + depthwise separable blocks"),
    ):
        rows = layer_table(name)
        n = len(rows)
        ax.set_xlim(0, 1)
        ax.set_ylim(0, n + 0.6)
        ax.axis("off")
        for i, (lname, kind, spec, in_shape, out_shape, nparam) in enumerate(rows):
            y = n - i - 0.35
            fc = C_ACC if kind in ("DWConv", "PWConv") else C_BOX
            _box(ax, 0.02, y, 0.96, 0.72,
                 f"{kind:<7}{spec:<12}  {str(in_shape):<12} -> {str(out_shape):<12}"
                 f"  params {nparam:,}", fc=fc, fs=8)
        ax.set_title(title, fontsize=9.5, color="#111827")
    fig.suptitle("Comparison of network layers between BaselineCNN and CompactDSCNN",
                 fontsize=11, fontweight="bold", color="#111827")
    fig.tight_layout()
    config.ensure_dirs()
    out = config.FIGURE_DIR / "fig2_layer_comparison.png"
    fig.savefig(out, dpi=300, bbox_inches="tight")
    plt.close(fig)
    return out


if __name__ == "__main__":
    print("saved:", fig_pipeline())
    print("saved:", fig_layers())
