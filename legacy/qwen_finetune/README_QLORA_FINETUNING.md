# Gemma4 QLoRA Finetuning for Xenium Signal/Noise Classification

A comprehensive script for efficiently finetuning Google's Gemma4 model using **CLIP-style contrastive learning** and **QLoRA** (Quantized LoRA) on Xenium spatial proteomics data.

## Overview

This finetuning approach combines:

- **4-bit Quantization**: Reduces memory footprint for large models
- **LoRA (Low-Rank Adaptation)**: Efficient parameter-efficient finetuning with only ~1% trainable parameters
- **CLIP-style Contrastive Loss**: Aligns image and text modalities for better signal/noise discrimination
- **Dual-path Architecture**: Processes both "grounded" (with image) and "blind" (without image) prompts to reduce hallucination

## Features

✅ Memory-efficient 4-bit quantization (QLoRA)
✅ CLIP-style contrastive learning for multimodal training
✅ Xenium protein image + gene expression integration
✅ Automatic train/val/test splitting
✅ Tensorboard monitoring and checkpointing
✅ Easy configuration via JSON
✅ SLURM job submission support

## Installation

### Requirements

```bash
pip install transformers peft bitsandbytes accelerate
pip install torch torchvision --index-url https://download.pytorch.org/whl/cu121  # PyTorch with CUDA
pip install pandas scikit-learn pillow tensorboard wandb
```

### Optional Enhancements

For faster attention mechanisms:
```bash
pip install flash-attn
```

## Usage

### 1. Quick Start

Run with default configuration:

```bash
python finetune_gemma4_qlora.py
```

### 2. Custom Configuration

Create a JSON config file (e.g., `my_config.json`):

```json
{
  "output_dir": "my_qlora_checkpoints",
  "num_train_epochs": 5,
  "per_device_train_batch_size": 4,
  "learning_rate": 3e-4,
  "lora_r": 32,
  "temperature": 0.05
}
```

Run with custom config:

```bash
python finetune_gemma4_qlora.py my_config.json
```

### 3. SLURM Job Submission

Submit to cluster:

```bash
sbatch finetune_gemma4_qlora.slurm config_qlora_default.json
```

Monitor progress:

```bash
tail -f logs/gemma4_qlora_finetune_*.err
tensorboard --logdir=gemma4_qlora_checkpoints/runs
```

## Configuration Parameters

### Model Configuration

| Parameter | Default | Description |
|-------------|---------|-------------|
| `model_id` | `google/gemma-4-31B-it` | Base model to finetune |
| `cache_dir` | HF cache path | Hugging Face cache directory |
| `load_in_4bit` | `true` | Use 4-bit quantization |
| `bnb_4bit_quant_type` | `nf4` | Quantization type (nf4 or fp4) |

### LoRA Configuration

| Parameter | Default | Description |
|-------------|---------|-------------|
| `lora_r` | `64` | LoRA rank |
| `lora_lora_alpha` | `128` | LoRA scaling factor |
| `lora_dropout` | `0.05` | LoRA dropout rate |
| `lora_target_modules` | `["q_proj", "v_proj", "k_proj", "o_proj"]` | Modules to apply LoRA |

### Training Configuration

| Parameter | Default | Description |
|-------------|---------|-------------|
| `num_train_epochs` | `3` | Number of training epochs |
| `per_device_train_batch_size` | `2` | Batch size per GPU |
| `gradient_accumulation_steps` | `4` | Gradient accumulation for larger effective batch |
| `learning_rate` | `2e-4` | Learning rate |
| `warmup_steps` | `100` | Warmup steps |
| `eval_steps` | `50` | Evaluation frequency |

### CLIP Loss Configuration

| Parameter | Default | Description |
|-------------|---------|-------------|
| `temperature` | `0.07` | Temperature for contrastive loss |
| `contrastive_weight` | `0.7` | Weight of contrastive loss (0.7-0.3 generation) |

### Dataset Configuration

| Parameter | Default | Description |
|-------------|---------|-------------|
| `dataset_root` | `dt_out/dl_dataset` | Path to dataset |
| `test_size` | `0.15` | Test set fraction |
| `val_size` | `0.15` | Validation set fraction |
| `max_samples` | `null` | Limit samples per protein (null = all) |
| `include_expression_context` | `true` | Include gene expression context |

## Architecture Details

### CLIP-style Contrastive Loss

The finetuning uses a CLIP-inspired loss that aligns image and text representations:

```
Loss = 0.7 * L_image_grounded_text 
     + 0.2 * L_image_blind_text  
     + 0.1 * L_image_image

where:
- L_image_grounded_text: alignment between image and text with image context
- L_image_blind_text: regularization to prevent hallucination
- L_image_image: encourages separation between different images
```

### Dual-Path Prompting

The model processes two prompts for each image:

1. **Grounded**: With image + gene expression context
2. **Blind**: Without image (text + gene expression only)

This approach helps the model learn to:
- Use visual evidence for signal detection
- Avoid hallucinating from text alone
- Balance multimodal information appropriately

### Dataset Structure

Expected directory structure:

```
dt_out/
├── dl_dataset/
│   ├── master_sheet.csv (required)
│   ├── dapi/
│   └── proteins/
│       ├── alphasma/
│       ├── beta-catenin/
│       ├── cd45/
│       └── [other markers]/
└── [other datasets]/
```

The `master_sheet.csv` should include:
- `cell_id`: Unique cell identifier
- `protein_*_image`: Path to protein channel images
- `genes`: Gene expression context (optional)

## Output Structure

After finetuning, the following files are saved:

```
gemma4_qlora_checkpoints/
├── checkpoint-500/
├── checkpoint-1000/
├── final/
│   ├── adapter_config.json
│   ├── adapter_model.bin
│   ├── config.json
│   ├── preprocessor_config.json
│   └── tokenizer.model
├── runs/
│   └── [tensorboard logs]/
├── test_results.json
└── training_log.txt
```

## Memory Requirements

Estimated GPU memory usage:

| Component | Memory |
|-----------|--------|
| Model (4-bit quantized) | ~15-20 GB |
| LoRA adapters | ~0.5 GB |
| Activations (batch=2) | ~8 GB |
| Optimizer states | ~3-4 GB |
| **Total** | **~30-35 GB** |

For reference, the full model (float32) requires ~120 GB.

## Optimization Tips

### For Better Performance

1. **Increase `lora_r` to 128-256** for stronger adaptation
2. **Reduce `temperature`** to 0.01-0.05 for sharper contrast
3. **Increase `contrastive_weight`** to 0.8-0.9 if multimodal alignment is critical

### For Faster Training

1. **Increase `per_device_train_batch_size`** (if GPU memory allows)
2. **Reduce `num_train_epochs`** to 1-2 for quick iteration
3. **Use `eval_steps=100`** to reduce validation frequency
4. **Enable flash-attention** (`pip install flash-attn`)

### For Regularization

1. **Increase `lora_dropout`** to 0.1-0.2
2. **Reduce `learning_rate`** to 1e-4
3. **Increase `warmup_steps`** to 500+

## Inference with Finetuned Model

After finetuning, use the model for inference:

```python
from peft import AutoPeftModelForCausalLM
from transformers import AutoProcessor

# Load finetuned model
model = AutoPeftModelForCausalLM.from_pretrained("gemma4_qlora_checkpoints/final")
processor = AutoProcessor.from_pretrained("gemma4_qlora_checkpoints/final")

# Prepare input
from PIL import Image
image = Image.open("path/to/image.jpg").convert("RGB")
prompt = "Analyze this image for signal/noise classification... [prompt]"

messages = [{"role": "user", "content": [
    {"type": "image", "image": image},
    {"type": "text", "text": prompt}
]}]

chat_text = processor.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
inputs = processor(text=[chat_text], images=[image], return_tensors="pt")

# Generate
outputs = model.generate(**inputs, max_new_tokens=256)
response = processor.batch_decode(outputs, skip_special_tokens=True)[0]
print(response)
```

## Troubleshooting

### Out of Memory (OOM)

- Reduce `per_device_train_batch_size` (try 1)
- Increase `gradient_accumulation_steps` (try 8)
- Reduce `max_new_tokens`

### Slow Training

- Enable flash-attention: `pip install flash-attn`
- Reduce number of trainable LoRA modules
- Use `eval_steps` > 100 to reduce validation overhead

### Poor Convergence

- Try higher `learning_rate` (e.g., 5e-4)
- Increase `num_train_epochs` to 5+
- Reduce `temperature` for sharper contrasts
- Ensure data is properly loaded by checking dataset shapes

### CUDA Out of Memory During Model Loading

Ensure:
```bash
nvidia-smi  # Check available GPU memory
```

If still insufficient, try:
- Using CPU offloading: set `device_map="cpu"`
- Sequential model loading with `device_map={"": "cpu"}`

## Literature & References

- **QLoRA**: Dettmers et al., "QLoRA: Efficient Finetuning of Quantized LLMs" (https://arxiv.org/abs/2305.14314)
- **CLIP**: Radford et al., "Learning Transferable Models for Multimodal Learning" (https://arxiv.org/abs/2103.14030)
- **LoRA**: Hu et al., "LoRA: Low-Rank Adaptation of Large Language Models" (https://arxiv.org/abs/2106.09685)
- **Gemma**: Google Team, "Gemma: Open Models Based on Gemini Research and Technology" (https://arxiv.org/abs/2403.08295)

## Citation

If you use this codebase, please cite:

```bibtex
@software{gemma4_qlora_xenium,
  title={Gemma4 QLoRA Finetuning for Xenium Signal/Noise Classification},
  author={Your Name},
  year={2026},
  url={https://github.com/yourusername/xenium-gemma4}
}
```

## License

MIT License

## Questions & Support

For issues or questions:
1. Check the Troubleshooting section
2. Review error logs in `logs/`
3. Enable debug logging by setting `export TRANSFORMERS_VERBOSITY=debug`
4. Check tensorboard: `tensorboard --logdir=gemma4_qlora_checkpoints/runs`
