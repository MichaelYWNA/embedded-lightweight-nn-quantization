# Implementation and manuscript settings

The repository archives the supplied experiment scripts. The example output was generated using their default configuration. The values below compare those scripts with the supplied manuscript.

| Item | Manuscript | Repository default |
| --- | --- | --- |
| Dataset and splits | scikit-learn `load_digits`, stratified 80:20 splits with seeds 11, 22, and 33 | Same dataset, normalization, and split seeds |
| Training | Adam, 35 epochs, learning rate 0.001, weight decay 0.0001, batch size 64 | Adam, 150 epochs, initial learning rate 0.002 with cosine annealing, weight decay 0.0005, batch size 64 |
| Parameter counts | TinyStandardCNN 10,402 and CompactDSCNN 5,498 | TinyStandardCNN 10,346 and CompactDSCNN 5,466. MLP and BaselineCNN counts match the manuscript, as do all four MAC counts |
| Weight scale | One symmetric scale per weight tensor | One symmetric scale per output channel by default, with per-tensor mode available in `config.py` |
| Parameter footprint | Accounts for the quantized weight payload, retained FP32 parameters, and quantization scales | Idealized `all learnable parameters × bit width / 8 / 1024`. The estimate places every parameter, including biases, at the selected width and omits scale overhead |
| CPU latency | One thread, 100 warm-up forwards, mean of 1,000 timed single-sample FP32 forwards | One thread, five interleaved rounds, each with 50 warm-ups and 300 timed FP32 forwards. The result is the median of the round medians |

`--epochs 35` sets the epoch count from the manuscript. For a closer configuration match, also set `LR = 1e-3`, `WEIGHT_DECAY = 1e-4`, `LR_SCHEDULE = None`, and `QUANT_GRANULARITY = "per_tensor"` in `config.py`. Set `LATENCY_WARMUP = 100`, `LATENCY_RUNS = 1000`, `LATENCY_ROUNDS = 1`, and `LATENCY_STAT = "mean"` to match the reported timing protocol. Exact accuracy and latency may vary with the environment.

The original `PAPER_REFERENCE` dictionary supplies display values in the generated report. For FP32 storage it uses 41.08 and 21.93 KiB for TinyStandardCNN and CompactDSCNN, as quoted in the manuscript's Table III. Table II lists 40.63 and 21.48 KiB. The code calculates 40.41 and 21.35 KiB from its own parameter counts. Use the units and storage convention of the specific table when comparing values.
