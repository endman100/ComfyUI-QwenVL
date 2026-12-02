# NVIDIA Qwen3.8-27B NVFP4

Use the complete [NVIDIA ModelOpt checkpoint](https://huggingface.co/nvidia/Qwen3.8-27B-NVFP4),
including its safetensors index and shards. The converter needs Python and PyTorch
on CPU, and about 21.1 GB of free space for the output.

```powershell
python tools/convert.py D:\models\nvidia\Qwen3.8-27B-NVFP4 D:\ComfyUI\models\text_encoders\Qwen3.8-27B-NVIDIA-NVFP4.safetensors
```

The converter rearranges packed NVFP4 nibbles and block scales, preserves FP8,
BF16 vision and calibrated scales, and leaves out MTP. It does not quantize again.
A completed file is published under its final name without overwriting an existing model.

With Blackwell and ComfyUI DynamicVRAM, select **Qwen3.8-27B NVIDIA NVFP4 (ComfyUI)**
in the base **AILab QwenVL** node. The checkpoint sets the quantization, and this
tagging path uses greedy decoding with thinking disabled. Set `keep_model_loaded`
to false to release this model after inference.
