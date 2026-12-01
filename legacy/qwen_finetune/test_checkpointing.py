import torch
from transformers import Qwen2_5_VLForConditionalGeneration
from peft import LoraConfig, get_peft_model, prepare_model_for_kbit_training
from transformers import BitsAndBytesConfig

bnb_config = BitsAndBytesConfig(
    load_in_4bit=True,
    bnb_4bit_compute_dtype=torch.bfloat16,
    bnb_4bit_quant_type="nf4",
    bnb_4bit_use_double_quant=True,
)

model = Qwen2_5_VLForConditionalGeneration.from_pretrained(
    "Qwen/Qwen2.5-VL-7B-Instruct",
    quantization_config=bnb_config,
    device_map={"":0},
    torch_dtype=torch.bfloat16,
    cache_dir="/home/yzy21/yy/huggingface",
    attn_implementation="sdpa",
)
model.config.use_cache = False
model = prepare_model_for_kbit_training(model)
model.gradient_checkpointing_enable()

# Ensure linear dtype logic
for module in model.modules():
    if isinstance(module, torch.nn.Linear) and module.weight.dtype == torch.float32:
        module.to(torch.bfloat16)
if hasattr(model, "visual"):
    model.visual.to(torch.bfloat16)

# LoRA
lora_config = LoraConfig(
    r=64, lora_alpha=128, target_modules=["q_proj", "v_proj", "k_proj", "o_proj"]
)
model = get_peft_model(model, lora_config)

# Run a dummy input
input_ids = torch.randint(0, 1000, (1, 10), device="cuda:0")
attention_mask = torch.ones((1, 10), device="cuda:0")

print("Running pure text forward...")
out = model(input_ids=input_ids, attention_mask=attention_mask, output_hidden_states=True)
loss = out.hidden_states[-1].sum()
loss.backward()
print("Max grad text:", next(iter(model.parameters())).grad)

pixel_values = torch.randn((1, 3, 28, 28), dtype=torch.bfloat16, device="cuda:0")
# wait qwen2.5-vl patches
pixel_values = torch.randn((10, 1176), dtype=torch.bfloat16, device="cuda:0")
image_grid_thw = torch.tensor([[1, 2, 2]], device="cuda:0")
input_ids_vis = torch.cat([input_ids, torch.tensor([[151655]*10], device="cuda:0")], dim=1)
attention_mask_vis = torch.ones((1, 20), device="cuda:0")

model.zero_grad()
print("Running vision forward...")
out = model(input_ids=input_ids_vis, attention_mask=attention_mask_vis, output_hidden_states=True, pixel_values=pixel_values, image_grid_thw=image_grid_thw)
loss = out.hidden_states[-1].sum()
loss.backward()
print("Max grad vis:", next(iter(model.parameters())).grad)

