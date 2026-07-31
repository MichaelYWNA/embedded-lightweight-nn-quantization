# Simulated weight quantization

The experiment first trains a floating-point model. For each seed and model, it then evaluates the same trained weights at FP32 and after separate INT8 and INT4 quantize–dequantize passes.

For each weight tensor or output channel, the symmetric scale is `max(abs(weight)) / qmax`, where `qmax` is 127 for INT8 or 7 for INT4. The code rounds and clamps the scaled values, then multiplies them by the scale to produce FP32 weights. Biases and activations stay in FP32. The model definitions disable batch normalization by default.

`QUANT_GRANULARITY` in [config.py](../config.py) selects either `"per_channel"` (the repository default) or `"per_tensor"` (the granularity described by the manuscript). The latter changes the quantization scale calculation while leaving the other script settings in place.

The relative error in the raw CSV is the Euclidean norm of the weight error across quantized tensors divided by the norm of the original weights. Accuracy and this error describe the effect of representing the weights at a lower precision. Forward passes still use PyTorch FP32 operators.
