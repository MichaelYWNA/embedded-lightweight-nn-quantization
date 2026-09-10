# Model architectures

The models take `1 × 8 × 8` inputs and output ten class logits. Every run uses the same stratified 80:20 split for all models at a given seed.

| Model | Main layers |
| --- | --- |
| MLP | Flatten, then linear layers of width 128, 64, and 10 |
| TinyStandardCNN | 3 × 3 convolutions of width 8, 16, and 32, with pooling after the second and third convolutions, then a 32-unit hidden layer and classifier |
| BaselineCNN | 3 × 3 convolutions of width 32 and 64, each followed by pooling, then a 128-unit hidden layer and classifier |
| CompactDSCNN | 8-channel stem, two depthwise/pointwise blocks of output width 16 and 32 with pooling, then a 32-unit hidden layer and classifier |

[metrics.py](../metrics.py) runs a sample through each model and counts MACs from convolution and linear layer shapes. Its parameter count includes all learnable parameters. The [layer diagram](figures/fig2_layer_comparison.png) was regenerated from the Python definitions. The [workflow diagram](figures/fig1_pipeline.png) illustrates how the measurements inform model selection. The scripts generate comparison tables for that step.
