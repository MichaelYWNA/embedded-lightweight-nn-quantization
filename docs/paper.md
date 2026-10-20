# Paper

Muchenang Wen and Linkai Liu. “Lightweight Neural Network Architecture and Simulated Weight Quantization Under Embedded Resource Constraints.” *2026 7th International Conference on Electronic Communication and Artificial Intelligence (ICECAI)*, pp. 639–643, IEEE, 2026. [IEEE proceedings article](https://doi.org/10.1109/ICECAI72248.2026.11809254)

The study compares four small PyTorch models for handwritten digit recognition. It examines whether a compact topology and simulated post-training weight quantization can reduce the estimated resources required while preserving accuracy.

In the supplied manuscript, CompactDSCNN has 5,498 learnable parameters and 32,320 MACs per sample. Its mean test accuracy is 98.43% in FP32, 98.52% with simulated INT8 weights, and 96.48% with simulated INT4 weights. The single-thread x86 benchmark reports higher FP32 latency for CompactDSCNN than for BaselineCNN despite the reduction in MACs. The measurements apply to the 8 × 8 digit task and the reported CPU setup.

For the repository scripts and new sample measurements, use the [experiment guide](reproduce.md) and [settings comparison](paper-comparison.md).
