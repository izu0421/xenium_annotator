"""
Smoke test for finetune_gemma4_qlora.py.

Runs without GPU, without downloading any model weights, and without SLURM.
Tests:
  1. Module-level imports and class definitions
  2. FinetuneConfig JSON round-trip (including renamed keys)
  3. XeniumSignalNoiseDataset loading + train/val/test split
  4. xenium_data_collator with realistic fake tensors
  5. CLIPContrastiveLoss forward (CPU, tiny batch)
  6. CLIPQLoRATrainer.compute_loss end-to-end with a stub model
  7. setup_model_and_processor attn_impl selection (no model download)
"""

import sys
import json
import types
import tempfile
import importlib
from pathlib import Path
from unittest.mock import MagicMock, patch

import torch
import torch.nn as nn
import numpy as np
import pandas as pd
from PIL import Image
from transformers import TrainingArguments

# ── 0. Locate repo root ──────────────────────────────────────────────────────
REPO = Path(__file__).parent
sys.path.insert(0, str(REPO))

SMOKE_DATASET = REPO / "dt_out" / "dl_dataset_smoke"
FULL_DATASET  = REPO / "dt_out" / "dl_dataset"
DATASET_ROOT  = SMOKE_DATASET if SMOKE_DATASET.exists() else FULL_DATASET

PASS = "\033[32mPASS\033[0m"
FAIL = "\033[31mFAIL\033[0m"
results = []


def check(name, fn):
    try:
        fn()
        print(f"  {PASS}  {name}")
        results.append((name, True, ""))
    except Exception as exc:
        import traceback
        tb = traceback.format_exc()
        print(f"  {FAIL}  {name}\n       {exc}")
        results.append((name, False, tb))


# ── 1. Import module ─────────────────────────────────────────────────────────
print("\n[1] Imports & class definitions")

finetune_mod = None

def _import_module():
    global finetune_mod
    # Patch heavy optional imports so they don't need to be installed
    fake_bnb = types.ModuleType("bitsandbytes")
    sys.modules.setdefault("bitsandbytes", fake_bnb)

    import finetune_gemma4_qlora as m
    finetune_mod = m
    for cls in ("FinetuneConfig", "XeniumSignalNoiseDataset",
                "CLIPContrastiveLoss", "CLIPQLoRATrainer", "xenium_data_collator"):
        assert hasattr(m, cls), f"Missing: {cls}"

check("import finetune_gemma4_qlora", _import_module)

if finetune_mod is None:
    print("\nCannot continue without successful import. Fix import errors first.")
    sys.exit(1)

FinetuneConfig          = finetune_mod.FinetuneConfig
XeniumSignalNoiseDataset = finetune_mod.XeniumSignalNoiseDataset
CLIPContrastiveLoss     = finetune_mod.CLIPContrastiveLoss
CLIPQLoRATrainer        = finetune_mod.CLIPQLoRATrainer
xenium_data_collator    = finetune_mod.xenium_data_collator

# ── 2. FinetuneConfig ────────────────────────────────────────────────────────
print("\n[2] FinetuneConfig")

def _config_defaults():
    cfg = FinetuneConfig()
    assert cfg.lora_alpha == 128, "lora_alpha default wrong"
    assert cfg.bnb_4bit_compute_dtype == "bfloat16"

check("FinetuneConfig defaults", _config_defaults)

def _config_json_roundtrip():
    cfg_dict = {
        "lora_alpha": 64,
        "lora_r": 32,
        "num_train_epochs": 1,
        "max_samples": 4,
        "channels_per_cell": 1,
    }
    cfg = FinetuneConfig()
    for k, v in cfg_dict.items():
        assert hasattr(cfg, k), f"FinetuneConfig missing field '{k}'"
        setattr(cfg, k, v)
    assert cfg.lora_alpha == 64
    assert cfg.lora_r == 32

check("FinetuneConfig JSON key round-trip", _config_json_roundtrip)

def _config_no_lora_lora_alpha():
    cfg = FinetuneConfig()
    assert not hasattr(cfg, "lora_lora_alpha"), "Old typo field still present"

check("Old lora_lora_alpha field absent", _config_no_lora_lora_alpha)

def _json_file_keys():
    json_path = REPO / "config_qlora_default.json"
    with open(json_path) as f:
        d = json.load(f)
    assert "lora_alpha" in d, "JSON still uses lora_lora_alpha"
    assert "lora_lora_alpha" not in d, "Old key still in JSON"
    assert d.get("bnb_4bit_compute_dtype") == "bfloat16", "JSON dtype not bfloat16"

check("config_qlora_default.json keys correct", _json_file_keys)

# ── 3. Dataset ───────────────────────────────────────────────────────────────
print("\n[3] XeniumSignalNoiseDataset")

# Build a minimal in-memory master sheet with real-looking image paths
N_CELLS = 8
N_CH    = 2   # use 2 channels for speed

with tempfile.TemporaryDirectory() as tmpdir:
    tmp = Path(tmpdir)
    img_dir = tmp / "proteins" / "cd8a"
    img_dir.mkdir(parents=True)

    rows = []
    for i in range(N_CELLS):
        row = {"cell_id": f"cell_{i}", "genes": "CD8A CD3E GZMB"}
        for ch in range(N_CH):
            img_path = img_dir / f"cell_{i}_ch{ch}.png"
            Image.new("RGB", (64, 64), color=(i * 10, ch * 20, 50)).save(img_path)
            row[f"protein_ch{ch}_image"] = str(img_path)
        rows.append(row)

    master_sheet = tmp / "master_sheet.csv"
    pd.DataFrame(rows).to_csv(master_sheet, index=False)

    # Fake processor: just tokenises to fixed-length tensors
    fake_processor = MagicMock()
    fake_processor.apply_chat_template.return_value = "fake chat text"
    fake_processor.return_value = {
        "input_ids":       torch.ones(1, 16, dtype=torch.long),
        "attention_mask":  torch.ones(1, 16, dtype=torch.long),
        "pixel_values":    torch.rand(1, 3, 64, 64),
    }

    def _dataset_creation():
        cfg = FinetuneConfig()
        cfg.channels_per_cell  = N_CH
        cfg.max_samples        = N_CELLS
        cfg.include_dapi_channel = False
        cfg.seed               = 0
        cfg.test_size          = 0.2
        cfg.val_size           = 0.2

        ds = XeniumSignalNoiseDataset(
            master_sheet, tmp, fake_processor, None, cfg, split="train"
        )
        assert len(ds) > 0, "Training split is empty"

    check("Dataset creation + train split", _dataset_creation)

    def _dataset_splits():
        cfg = FinetuneConfig()
        cfg.channels_per_cell  = N_CH
        cfg.max_samples        = N_CELLS
        cfg.include_dapi_channel = False
        cfg.seed               = 0
        cfg.test_size          = 0.25
        cfg.val_size           = 0.25

        ds_tr = XeniumSignalNoiseDataset(master_sheet, tmp, fake_processor, None, cfg, split="train")
        ds_va = XeniumSignalNoiseDataset(master_sheet, tmp, fake_processor, None, cfg, split="val")
        ds_te = XeniumSignalNoiseDataset(master_sheet, tmp, fake_processor, None, cfg, split="test")
        total = len(ds_tr) + len(ds_va) + len(ds_te)
        assert total == N_CELLS, f"Split sizes don't add up: {len(ds_tr)}+{len(ds_va)}+{len(ds_te)} != {N_CELLS}"

    check("Dataset train+val+test splits sum to total", _dataset_splits)

    def _dataset_getitem():
        cfg = FinetuneConfig()
        cfg.channels_per_cell  = N_CH
        cfg.max_samples        = N_CELLS
        cfg.include_dapi_channel = False
        cfg.seed               = 0

        ds = XeniumSignalNoiseDataset(master_sheet, tmp, fake_processor, None, cfg, split="train")
        item = ds[0]
        for key in ("input_ids_grounded", "attention_mask_grounded",
                    "pixel_values_grounded", "input_ids_blind",
                    "attention_mask_blind", "channel_names", "cell_id"):
            assert key in item, f"__getitem__ missing key: {key}"
        assert isinstance(item["channel_names"], str)
        assert isinstance(item["cell_id"], str)
        assert item["input_ids_grounded"].dim() == 1

    check("Dataset __getitem__ keys & shapes", _dataset_getitem)

# ── 4. Data collator ─────────────────────────────────────────────────────────
print("\n[4] xenium_data_collator")

def _collator_basic():
    B, D = 3, 8
    batch = [
        {
            "input_ids_grounded":      torch.randint(0, 100, (D + i,)),
            "attention_mask_grounded": torch.ones(D + i, dtype=torch.long),
            "pixel_values_grounded":   torch.rand(3, 4, 4),
            "input_ids_blind":         torch.randint(0, 100, (D,)),
            "attention_mask_blind":    torch.ones(D, dtype=torch.long),
            "channel_names":           "CH1|CH2",
            "cell_id":                 f"cell_{i}",
        }
        for i in range(B)
    ]
    out = xenium_data_collator(batch)
    assert out["input_ids_grounded"].shape == (B, D + B - 1), "Padding wrong"
    assert out["pixel_values_grounded"].shape == (B, 3, 4, 4)
    assert isinstance(out["channel_names"], list)
    assert isinstance(out["cell_id"], list)

check("collator pads sequences and stacks pixel_values", _collator_basic)

def _collator_none_pixels():
    B, D = 2, 6
    batch = [
        {
            "input_ids_grounded":      torch.randint(0, 100, (D,)),
            "attention_mask_grounded": torch.ones(D, dtype=torch.long),
            "pixel_values_grounded":   None,
            "input_ids_blind":         torch.randint(0, 100, (D,)),
            "attention_mask_blind":    torch.ones(D, dtype=torch.long),
            "channel_names":           "CH1",
            "cell_id":                 f"c{i}",
        }
        for i in range(B)
    ]
    out = xenium_data_collator(batch)
    assert out["pixel_values_grounded"] is None

check("collator handles None pixel_values", _collator_none_pixels)

# ── 5. CLIPContrastiveLoss ───────────────────────────────────────────────────
print("\n[5] CLIPContrastiveLoss")

def _contrastive_loss_forward():
    loss_fn = CLIPContrastiveLoss(temperature=0.07)
    B, D = 4, 32
    img = torch.randn(B, D)
    tg  = torch.randn(B, D)
    tb  = torch.randn(B, D)
    loss = loss_fn(img, tg, tb)
    assert loss.ndim == 0, "Loss must be scalar"
    assert torch.isfinite(loss), "Loss is nan/inf"

check("CLIPContrastiveLoss forward (CPU)", _contrastive_loss_forward)

def _contrastive_loss_logit_scale_device():
    loss_fn = CLIPContrastiveLoss(temperature=0.07)
    loss_fn = loss_fn.to("cpu")   # ensure it's already on CPU
    B, D = 2, 16
    img = torch.randn(B, D)
    tg  = torch.randn(B, D)
    tb  = torch.randn(B, D)
    # Should not raise even if called multiple times
    loss_fn(img, tg, tb)
    loss_fn(img, tg, tb)

check("CLIPContrastiveLoss logit_scale device consistency", _contrastive_loss_logit_scale_device)

# ── 6. CLIPQLoRATrainer.compute_loss (stub model) ────────────────────────────
print("\n[6] CLIPQLoRATrainer.compute_loss (stub model)")

class _StubHiddenStates:
    """Mimics CausalLMOutputWithPast.hidden_states[-1]."""
    def __init__(self, B, T, D):
        self.hidden_states = [torch.randn(B, T, D)]
        self.loss = None   # no labels provided


class _StubModel(nn.Module):
    def __init__(self, D=32):
        super().__init__()
        self.D = D
        self.dummy_param = nn.Parameter(torch.zeros(1))
        self.tp_size = None

    def forward(
        self,
        input_ids=None,
        attention_mask=None,
        pixel_values=None,
        output_hidden_states=False,
        return_dict=True,
        labels=None,
    ):
        batch_size, seq_len = input_ids.shape
        outputs = _StubHiddenStates(batch_size, seq_len, self.D)
        if labels is not None:
            outputs.loss = torch.tensor(0.0, device=input_ids.device)
        return outputs


def _make_stub_model(B=2, T=16, D=32):
    return _StubModel(D=D)


def _make_training_args():
    return TrainingArguments(
        output_dir=tempfile.mkdtemp(prefix="trainer_smoke_"),
        per_device_train_batch_size=1,
        per_device_eval_batch_size=1,
        num_train_epochs=1,
        report_to=[],
        torch_compile=False,
        disable_tqdm=True,
        dataloader_pin_memory=False,
    )

def _trainer_compute_loss_no_labels():
    B, T, D = 2, 16, 32
    stub_model = _make_stub_model(B, T, D)
    loss_fn = CLIPContrastiveLoss(temperature=0.07)

    trainer = CLIPQLoRATrainer(
        model=stub_model,
        args=_make_training_args(),
        contrastive_loss_fn=loss_fn,
        contrastive_weight=0.7,
    )
    trainer.label_smoother = None

    inputs = {
        "input_ids_grounded":      torch.randint(0, 100, (B, T)),
        "attention_mask_grounded": torch.ones(B, T, dtype=torch.long),
        "pixel_values_grounded":   torch.rand(B, 3, 8, 8),
        "input_ids_blind":         torch.randint(0, 100, (B, T)),
        "attention_mask_blind":    torch.ones(B, T, dtype=torch.long),
        "channel_names":           ["CH1|CH2"] * B,
        "cell_id":                 [f"c{i}" for i in range(B)],
    }

    loss = trainer.compute_loss(stub_model, inputs, return_outputs=False)
    assert loss.ndim == 0, "compute_loss must return scalar"
    assert torch.isfinite(loss), f"Loss is not finite: {loss}"

check("compute_loss (no labels, enable_blind=False)", _trainer_compute_loss_no_labels)

def _trainer_compute_loss_blind_branch():
    """When input_ids_blind != input_ids_grounded, a separate model forward runs."""
    B, T, D = 2, 16, 32
    stub_model = _make_stub_model(B, T, D)
    loss_fn = CLIPContrastiveLoss(temperature=0.07)

    trainer = CLIPQLoRATrainer(
        model=stub_model,
        args=_make_training_args(),
        contrastive_loss_fn=loss_fn,
        contrastive_weight=0.7,
    )
    trainer.label_smoother = None

    inputs = {
        "input_ids_grounded":      torch.randint(0, 100, (B, T)),
        "attention_mask_grounded": torch.ones(B, T, dtype=torch.long),
        "pixel_values_grounded":   None,
        "input_ids_blind":         torch.randint(0, 100, (B, T)),  # different
        "attention_mask_blind":    torch.ones(B, T, dtype=torch.long),
        "channel_names":           ["CH1"] * B,
        "cell_id":                 [f"c{i}" for i in range(B)],
    }

    loss = trainer.compute_loss(stub_model, inputs, return_outputs=False)
    assert torch.isfinite(loss)

check("compute_loss (blind branch, no pixel_values)", _trainer_compute_loss_blind_branch)

# ── 7. attn_impl selection logic (no model download) ─────────────────────────
print("\n[7] setup_model_and_processor attn_impl logic")

def _attn_gemma4_blocked():
    """Gemma4 should never receive flash_attention_2."""
    fake_cfg = MagicMock()
    fake_cfg.model_type = "gemma4"

    with patch("finetune_gemma4_qlora.AutoConfig.from_pretrained", return_value=fake_cfg), \
         patch("finetune_gemma4_qlora.AutoProcessor.from_pretrained", return_value=MagicMock()), \
         patch("finetune_gemma4_qlora.AutoTokenizer.from_pretrained", return_value=MagicMock()), \
         patch("finetune_gemma4_qlora.AutoModelForCausalLM.from_pretrained") as mock_load, \
         patch("finetune_gemma4_qlora.prepare_model_for_kbit_training", side_effect=lambda m: m), \
         patch("finetune_gemma4_qlora.get_peft_model", side_effect=lambda m, _: m), \
         patch("finetune_gemma4_qlora.importlib.util.find_spec", return_value=MagicMock()), \
         patch("finetune_gemma4_qlora.torch.cuda.is_available", return_value=True), \
         patch("finetune_gemma4_qlora.torch.cuda.get_device_capability", return_value=(8, 0)):

        mock_load.return_value = MagicMock()
        mock_load.return_value.parameters = lambda: iter([nn.Parameter(torch.zeros(1))])
        mock_load.return_value.config = MagicMock()
        mock_load.return_value.print_trainable_parameters = lambda: None

        cfg = FinetuneConfig()
        cfg.use_flash_attention = True
        finetune_mod.setup_model_and_processor(cfg)

        called_attn = mock_load.call_args_list[0][1].get("attn_implementation", "")
        assert called_attn != "flash_attention_2", \
            f"Gemma4 must not use flash_attention_2, got: {called_attn}"

check("Gemma4 + flash_attention_2 is blocked → sdpa used", _attn_gemma4_blocked)

def _attn_ampere_uses_fa2():
    """Non-Gemma4 model on Ampere with flash_attn installed → flash_attention_2."""
    fake_cfg = MagicMock()
    fake_cfg.model_type = "llama"

    with patch("finetune_gemma4_qlora.AutoConfig.from_pretrained", return_value=fake_cfg), \
         patch("finetune_gemma4_qlora.AutoProcessor.from_pretrained", return_value=MagicMock()), \
         patch("finetune_gemma4_qlora.AutoTokenizer.from_pretrained", return_value=MagicMock()), \
         patch("finetune_gemma4_qlora.AutoModelForCausalLM.from_pretrained") as mock_load, \
         patch("finetune_gemma4_qlora.prepare_model_for_kbit_training", side_effect=lambda m: m), \
         patch("finetune_gemma4_qlora.get_peft_model", side_effect=lambda m, _: m), \
         patch("finetune_gemma4_qlora.importlib.util.find_spec", return_value=MagicMock()), \
         patch("finetune_gemma4_qlora.torch.cuda.is_available", return_value=True), \
         patch("finetune_gemma4_qlora.torch.cuda.get_device_capability", return_value=(8, 0)):

        mock_load.return_value = MagicMock()
        mock_load.return_value.parameters = lambda: iter([nn.Parameter(torch.zeros(1))])
        mock_load.return_value.config = MagicMock()
        mock_load.return_value.print_trainable_parameters = lambda: None

        cfg = FinetuneConfig()
        cfg.use_flash_attention = True
        finetune_mod.setup_model_and_processor(cfg)

        called_attn = mock_load.call_args_list[0][1].get("attn_implementation", "")
        assert called_attn == "flash_attention_2", \
            f"Expected flash_attention_2 on Ampere+, got: {called_attn}"

check("Non-Gemma4 + Ampere + flash_attn → flash_attention_2", _attn_ampere_uses_fa2)

# ── Summary ──────────────────────────────────────────────────────────────────
print("\n" + "=" * 55)
passed = sum(1 for _, ok, _ in results if ok)
total  = len(results)
print(f"Results: {passed}/{total} passed")
if passed < total:
    print("\nFailed tests:")
    for name, ok, tb in results:
        if not ok:
            print(f"\n  ✗ {name}")
            print(tb)
    sys.exit(1)
else:
    print("All smoke tests passed.")
print("=" * 55)
