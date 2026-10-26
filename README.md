# Lightweight Neural Networks and Simulated Weight Quantization

Experiment code for the IEEE ICECAI 2026 paper *Lightweight Neural Network Architecture and Simulated Weight Quantization Under Embedded Resource Constraints*. The project compares MLP, TinyStandardCNN, BaselineCNN, and CompactDSCNN on scikit-learn's `load_digits` dataset. [IEEE proceedings article](https://doi.org/10.1109/ICECAI72248.2026.11809254)

The INT8 and INT4 experiments quantize trained convolutional and linear weights, then dequantize them for FP32 inference. The evaluation reports accuracy, learnable parameters, MACs, estimated parameter storage, and single-thread CPU FP32 latency.

## Run

With the virtual environment active, install the dependencies and run the experiment:

```bash
python -m pip install -r requirements.txt
python run_all.py
python make_figures.py
```

See the [experiment guide](docs/reproduce.md) for setup and a one-epoch check. The [example CPU run](examples/cpu-run/) includes all 12 model/seed records and the generated comparison tables.

## Documentation

- [Paper citation and findings](docs/paper.md)
- [Model architectures and diagrams](docs/architecture.md)
- [Simulated weight quantization](docs/quantization.md)
- [Differences between the supplied script defaults and the manuscript](docs/paper-comparison.md)

## Archive

The 22 weekly commit dates from June through October 2026 are retrospective labels assigned when organizing the supplied materials. They document the sequence of the archive.
