# Example CPU run

These files were generated during repository packaging from a full run of the supplied scripts. The run used the repository defaults (four models, three seeds, 150 epochs, per-channel simulated weight quantization) and the CPU device. The operating system was Windows 11 x86-64. Package versions were Python 3.13.7, PyTorch 2.11.0+cu128, NumPy 2.3.5, scikit-learn 1.7.2, and Matplotlib 3.10.7. The installed PyTorch build has CUDA support. This run used CPU throughout. The shell set `OMP_NUM_THREADS=1` and `MKL_NUM_THREADS=1`.

- [Raw rows](raw_results.csv) list 12 model/seed combinations, each with three accuracy values and both quantization errors.
- [FP32 complexity](table2_fp32.csv), [architecture comparison](table3_tiny_vs_compact.csv), [accuracy by weight precision](table4_bitwidth.csv), and [INT8 storage estimates](table5_int8.csv) summarize the run.
- [Latency](table6_latency.csv) measures single-sample FP32 forward passes. The raw CSV repeats each model's aggregate latency across its three seed rows.
- [Generated report](RESULTS.md) includes the values built into the original comparison script. See the [settings comparison](../../docs/paper-comparison.md) for differences from the supplied manuscript.
