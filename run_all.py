"""一键复现论文表 2~表 6。

用法：
    python run_all.py                 # 跑全部 4 个模型 x 3 个划分，含延迟测试
    python run_all.py --no-latency    # 跳过 CPU 延迟测试（只出精度 / 复杂度）
    python run_all.py --models MLP CompactDSCNN --seeds 11

产物（results/）：
    raw_results.csv       每次「模型 x 种子」的原始记录
    table2_fp32.csv       FP32 精度、参数量、MAC、FP32 权重存储
    table3_tiny_vs_compact.csv
    table4_bitwidth.csv   不同权重量化位宽下的测试精度
    table5_int8.csv
    table6_latency.csv
    RESULTS.md            以上五张表 + 与论文原表的数值对照
"""

import argparse
import csv
import statistics
import sys
import time
from pathlib import Path

import torch

import config
from benchmark import configure_threads, measure_latency_ms
from data import dataset_summary, make_split
from metrics import complexity
from models import build_model
from quantize import quantize_model
from train_eval import evaluate, train_model


# ------------------------------------------------------------------ 小工具
def mean_std(values):
    """mean ± sample std（ddof=1），与论文的写法一致。"""
    if len(values) == 1:
        return float(values[0]), 0.0
    return statistics.fmean(values), statistics.stdev(values)


def fmt_acc(pair) -> str:
    return f"{pair[0]:.2f}±{pair[1]:.2f}"


def pct_change(new: float, old: float) -> str:
    if old == 0:
        return "-"
    return f"{(new - old) / old * 100.0:+.2f}%"


def write_csv(path: Path, header, rows):
    with open(path, "w", newline="", encoding="utf-8-sig") as f:
        w = csv.writer(f)
        w.writerow(header)
        w.writerows(rows)


# ------------------------------------------------------------------ 主流程
def run(models, seeds, do_latency: bool):
    config.ensure_dirs()
    print("=" * 78)
    print("环境:", sys.version.split()[0], "| torch", torch.__version__)
    print(dataset_summary())
    print(f"模型: {models} | 划分种子: {seeds} | epoch={config.EPOCHS} | "
          f"量化位宽: {config.QUANT_BITS}")
    print("=" * 78)

    raw = []          # 每个 model x seed 一条
    complexity_map = {}
    trained = {}      # 每个模型保留最后一个划分上训练好的实例，供延迟测试复用

    for name in models:
        complexity_map[name] = complexity(build_model(name))
        for seed in seeds:
            t0 = time.time()
            split = make_split(seed)
            model, _ = train_model(name, split)
            trained[name] = (model, split)
            acc_fp32 = evaluate(model, split.x_test, split.y_test)

            acc = {"fp32": acc_fp32}
            qerr = {}
            for bits in config.QUANT_BITS:
                qmodel, rel, _ = quantize_model(model, bits)
                acc[f"int{bits}"] = evaluate(qmodel, split.x_test, split.y_test)
                qerr[f"int{bits}"] = rel

            raw.append({
                "model": name, "seed": seed,
                "acc_fp32": acc_fp32,
                "acc_int8": acc.get("int8"), "acc_int4": acc.get("int4"),
                "latency_ms": None,
                "qerr_int8": qerr.get("int8"), "qerr_int4": qerr.get("int4"),
                "params": complexity_map[name]["params"],
                "macs": complexity_map[name]["macs"],
                "kib_fp32": complexity_map[name]["kib_fp32"],
                "kib_int8": complexity_map[name]["kib_int8"],
                "kib_int4": complexity_map[name]["kib_int4"],
            })

            print(f"[{name:<16}] seed={seed}  fp32={acc_fp32:6.2f}%  "
                  f"int8={acc.get('int8', float('nan')):6.2f}%  "
                  f"int4={acc.get('int4', float('nan')):6.2f}%  "
                  f"({time.time() - t0:.1f}s)", flush=True)

    # ---------------- 延迟测试单独成阶段：交替轮次，抵消机器频率漂移
    latency_map = {}
    if do_latency:
        print("\n--- FP32 单线程 CPU 延迟测试 ---", flush=True)
        configure_threads()
        rounds = {name: [] for name in models}
        for r in range(config.LATENCY_ROUNDS):
            for name in models:
                model, split = trained[name]
                rounds[name].append(measure_latency_ms(model, split.x_test[:1]))
        for name in models:
            latency_map[name] = statistics.median(rounds[name])
            print(f"[{name:<16}] latency={latency_map[name]:.3f} ms  "
                  f"rounds={[round(v, 3) for v in rounds[name]]}", flush=True)

    aggregate(raw, complexity_map, latency_map, do_latency)
    return raw, complexity_map


def aggregate(raw, complexity_map, latency_map, do_latency):
    models = []
    for r in raw:
        if r["model"] not in models:
            models.append(r["model"])

    for r in raw:
        r["latency_ms"] = latency_map.get(r["model"])

    stats = {}
    for m in models:
        rows = [r for r in raw if r["model"] == m]
        stats[m] = {
            "fp32": mean_std([r["acc_fp32"] for r in rows]),
            "int8": mean_std([r["acc_int8"] for r in rows]),
            "int4": mean_std([r["acc_int4"] for r in rows]),
            "latency": latency_map.get(m),
            **complexity_map[m],
        }

    # ---------------- raw
    write_csv(
        config.RESULT_DIR / "raw_results.csv",
        ["model", "seed", "acc_fp32", "acc_int8", "acc_int4", "latency_ms",
         "quant_rel_err_int8", "quant_rel_err_int4", "params", "macs",
         "kib_fp32", "kib_int8", "kib_int4"],
        [[r["model"], r["seed"], f"{r['acc_fp32']:.2f}",
          f"{r['acc_int8']:.2f}", f"{r['acc_int4']:.2f}",
          "" if r["latency_ms"] is None else f"{r['latency_ms']:.4f}",
          f"{r['qerr_int8']:.4f}", f"{r['qerr_int4']:.4f}",
          r["params"], r["macs"], f"{r['kib_fp32']:.2f}",
          f"{r['kib_int8']:.2f}", f"{r['kib_int4']:.2f}"] for r in raw],
    )

    # ---------------- table 2 / 4 / 5 / 6
    write_csv(config.RESULT_DIR / "table2_fp32.csv",
              ["Model", "FP32 Accuracy(%)", "Parameters", "MACs/Sample",
               "FP32 Parameter Storage(KiB)"],
              [[m, fmt_acc(stats[m]["fp32"]), stats[m]["params"], stats[m]["macs"],
                f"{stats[m]['kib_fp32']:.2f}"] for m in models])

    write_csv(config.RESULT_DIR / "table4_bitwidth.csv",
              ["Model", "FP32(%)", "INT8 Weights(%)", "INT4 Weights(%)"],
              [[m, fmt_acc(stats[m]["fp32"]), fmt_acc(stats[m]["int8"]),
                fmt_acc(stats[m]["int4"])] for m in models])

    write_csv(config.RESULT_DIR / "table5_int8.csv",
              ["Model", "INT8 Weight Accuracy", "Estimated Parameter Storage",
               "MACs/Sample"],
              [[m, f"{stats[m]['int8'][0]:.2f}%", f"{stats[m]['kib_int8']:.2f} KiB",
                stats[m]["macs"]] for m in models])

    if do_latency:
        write_csv(config.RESULT_DIR / "table6_latency.csv",
                  ["Model", "MACs/Sample",
                   "FP32 Inference Time per Sample on General-Purpose CPU"],
                  [[m, stats[m]["macs"], f"{stats[m]['latency']:.3f} ms"]
                   for m in models])

    # ---------------- table 3
    if "TinyStandardCNN" in stats and "CompactDSCNN" in stats:
        a, b = stats["TinyStandardCNN"], stats["CompactDSCNN"]
        write_csv(config.RESULT_DIR / "table3_tiny_vs_compact.csv",
                  ["Metric", "TinyStandardCNN", "CompactDSCNN", "Change"],
                  [["FP32 Accuracy", f"{a['fp32'][0]:.2f}%", f"{b['fp32'][0]:.2f}%",
                    f"{(b['fp32'][0] - a['fp32'][0]):+.2f} %"],
                   ["Parameters", a["params"], b["params"],
                    pct_change(b["params"], a["params"])],
                   ["MACs/Sample", a["macs"], b["macs"],
                    pct_change(b["macs"], a["macs"])],
                   ["FP32 Parameter Storage", f"{a['kib_fp32']:.2f} KiB",
                    f"{b['kib_fp32']:.2f} KiB", pct_change(b["kib_fp32"], a["kib_fp32"])],
                   ["INT8 Weight Parameter Storage", f"{a['kib_int8']:.2f} KiB",
                    f"{b['kib_int8']:.2f} KiB", pct_change(b["kib_int8"], a["kib_int8"])]])

    write_markdown(stats, models, do_latency)


def write_markdown(stats, models, do_latency):
    """生成 RESULTS.md：先给论文五张表的复现结果，再给与论文原值的对照。"""
    ref = config.PAPER_REFERENCE
    L = []
    L.append("# EI022 复现结果（自动生成）\n")
    L.append(f"- 数据：{config.DATA_NAME}，1797 条 8×8 样本，像素 ÷{config.PIXEL_SCALE:g} 归一化")
    L.append(f"- 划分：分层 8:2，随机种子 {list(config.SEEDS)}，结果取 mean ± sample std")
    L.append(f"- 训练：Adam lr={config.LR}, batch={config.BATCH_SIZE}, epochs={config.EPOCHS}，"
             f"四模型统一条件")
    L.append(f"- 量化：训练后 {config.QUANT_GRANULARITY} 对称量化，仅量化权重，"
             f"bias/BN/激活保持 FP32\n")

    L.append("## 表 2  FP32 精度、参数量、MAC 与权重存储\n")
    L.append("| Model | FP32 Accuracy(%) | Parameters | MACs/Sample | FP32 Parameter Storage(KiB) |")
    L.append("|---|---|---|---|---|")
    for m in models:
        s = stats[m]
        L.append(f"| {m} | {fmt_acc(s['fp32'])} | {s['params']:,} | {s['macs']:,} | {s['kib_fp32']:.2f} |")

    L.append("\n## 表 3  TinyStandardCNN 与 CompactDSCNN 结构对比\n")
    if "TinyStandardCNN" in stats and "CompactDSCNN" in stats:
        a, b = stats["TinyStandardCNN"], stats["CompactDSCNN"]
        L.append("| Metric | TinyStandardCNN | CompactDSCNN | Change |")
        L.append("|---|---|---|---|")
        L.append(f"| FP32 Accuracy | {a['fp32'][0]:.2f}% | {b['fp32'][0]:.2f}% | "
                 f"{b['fp32'][0] - a['fp32'][0]:+.2f} % |")
        L.append(f"| Parameters | {a['params']:,} | {b['params']:,} | "
                 f"{pct_change(b['params'], a['params'])} |")
        L.append(f"| MACs/Sample | {a['macs']:,} | {b['macs']:,} | "
                 f"{pct_change(b['macs'], a['macs'])} |")
        L.append(f"| FP32 Parameter Storage | {a['kib_fp32']:.2f} KiB | "
                 f"{b['kib_fp32']:.2f} KiB | {pct_change(b['kib_fp32'], a['kib_fp32'])} |")
        L.append(f"| INT8 Weight Parameter Storage | {a['kib_int8']:.2f} KiB | "
                 f"{b['kib_int8']:.2f} KiB | {pct_change(b['kib_int8'], a['kib_int8'])} |")

    L.append("\n## 表 4  不同权重位宽下的测试精度\n")
    L.append("| Model | FP32(%) | INT8 Weights(%) | INT4 Weights(%) |")
    L.append("|---|---|---|---|")
    for m in models:
        s = stats[m]
        L.append(f"| {m} | {fmt_acc(s['fp32'])} | {fmt_acc(s['int8'])} | {fmt_acc(s['int4'])} |")

    L.append("\n## 表 5  INT8 权重下的精度与资源\n")
    L.append("| Model | INT8 Weight Accuracy | Estimated Parameter Storage | MACs/Sample |")
    L.append("|---|---|---|---|")
    for m in models:
        s = stats[m]
        L.append(f"| {m} | {s['int8'][0]:.2f}% | {s['kib_int8']:.2f} KiB | {s['macs']:,} |")

    if do_latency:
        L.append("\n## 表 6  FP32 单线程 CPU 推理时间\n")
        L.append("| Model | MACs/Sample | FP32 Inference Time per Sample |")
        L.append("|---|---|---|")
        for m in models:
            s = stats[m]
            L.append(f"| {m} | {s['macs']:,} | {s['latency']:.3f} ms |")

    # ---------------- 与论文原值对照
    L.append("\n## 与论文原表的数值对照\n")
    L.append("| Model | 项目 | 论文值 | 代码实测 | 偏差 |")
    L.append("|---|---|---|---|---|")
    for m in models:
        if m not in ref:
            continue
        fp32, params, macs, kib, i8, kib8, i4, lat = ref[m]
        s = stats[m]
        L.append(f"| {m} | FP32 精度 | {fp32:.2f}% | {s['fp32'][0]:.2f}% | "
                 f"{s['fp32'][0] - fp32:+.2f} pp |")
        L.append(f"| {m} | 参数量 | {params:,} | {s['params']:,} | "
                 f"{pct_change(s['params'], params)} |")
        L.append(f"| {m} | MACs | {macs:,} | {s['macs']:,} | "
                 f"{pct_change(s['macs'], macs)} |")
        L.append(f"| {m} | INT8 精度 | {i8:.2f}% | {s['int8'][0]:.2f}% | "
                 f"{s['int8'][0] - i8:+.2f} pp |")
        L.append(f"| {m} | INT4 精度 | {i4:.2f}% | {s['int4'][0]:.2f}% | "
                 f"{s['int4'][0] - i4:+.2f} pp |")

    L.append("\n> 说明：参数量与 MACs 由模型结构解析式决定，是确定性数值；"
             "精度、延迟与机器 / 划分有关，三次划分取均值。"
             "对照表用于核对论文表 2~6 与代码是否自洽。")

    (config.RESULT_DIR / "RESULTS.md").write_text("\n".join(L) + "\n", encoding="utf-8")
    print(f"\n结果已写入 {config.RESULT_DIR}")
    print("\n".join(L[:6]))


def main():
    p = argparse.ArgumentParser(description="复现 EI022 轻量化网络与权重量化实验")
    p.add_argument("--models", nargs="*", default=list(config.MODEL_NAMES))
    p.add_argument("--seeds", nargs="*", type=int, default=list(config.SEEDS))
    p.add_argument("--epochs", type=int, default=None, help="临时覆盖训练轮次")
    p.add_argument("--no-latency", action="store_true", help="跳过 CPU 延迟测试")
    args = p.parse_args()

    if args.epochs:
        config.EPOCHS = args.epochs

    run(args.models, args.seeds, do_latency=not args.no_latency)


if __name__ == "__main__":
    main()
