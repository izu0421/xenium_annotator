"""
Smoke test for finetune_qwen_qlora.py.

Runs without GPU, without downloading model weights, and without SLURM.
Tests:
  1. Module-level imports and class definitions
  2. FinetuneConfig JSON round-trip
  3. XeniumSignalNoiseDataset loading + train/val/test split
  4. xenium_data_collator with Qwen image_grid_thw tensors
  5. CLIPContrastiveLoss forward (CPU, tiny batch)
  6. CLIPQLoRATrainer.compute_loss end-to-end with a stub model
  7. setup_model_and_processor attn_impl selection (no model download)
"""

import sys
import json
import types
import tempfile
from pathlib import Path
from unittest.mock import MagicMock, patch

import torch
import torch.nn as nn
import numpy as np
import pandas as pd
from PIL import Image
from transformers import TrainingArguments


REPO = Path(__file__).parent
sys.path.insert(0, str(REPO))

SMOKE_DATASET = REPO / "dt_out" / "dl_dataset_smoke"
FULL_DATASET = REPO / "dt_out" / "dl_dataset"
DATASET_ROOT = SMOKE_DATASET if SMOKE_DATASET.exists() else FULL_DATASET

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


print("\n[1] Imports & class definitions")

finetune_mod = None


def _import_module():
    global finetune_mod
    fake_bnb = types.ModuleType("bitsandbytes")
    sys.modules.setdefault("bitsandbytes", fake_bnb)

    import finetune_qwen_qlora as m

    finetune_mod = m
    for cls in (
        "FinetuneConfig",
        "XeniumSignalNoiseDataset",
        "CLIPContrastiveLoss",
        "CLIPQLoRATrainer",
        "xenium_data_collator",
    ):
        assert hasattr(m, cls), f"Missing: {cls}"


check("import finetune_qwen_qlora", _import_module)

if finetune_mod is None:
    print("\nCannot continue without successful import. Fix import errors first.")
    sys.exit(1)

FinetuneConfig = finetune_mod.FinetuneConfig
XeniumSignalNoiseDataset = finetune_mod.XeniumSignalNoiseDataset
CLIPContrastiveLoss = finetune_mod.CLIPContrastiveLoss
CLIPQLoRATrainer = finetune_mod.CLIPQLoRATrainer
xenium_data_collator = finetune_mod.xenium_data_collator


print("\n[2] FinetuneConfig")


def _config_defaults():
    cfg = FinetuneConfig()
    assert cfg.model_id == "Qwen/Qwen2.5-VL-7B-Instruct"
    assert cfg.lora_alpha == 128
    assert cfg.attn_implementation == "flash_attention_2"


check("FinetuneConfig defaults", _config_defaults)


def _config_json_roundtrip():
    cfg_dict = {
        "lora_alpha": 64,
        "lora_r": 32,
        "num_train_epochs": 1,
        "max_samples": 4,
        "channels_per_cell": 1,
        "enable_blind": True,
    }
    cfg = FinetuneConfig()
    for key, value in cfg_dict.items():
        assert hasattr(cfg, key), f"FinetuneConfig missing field '{key}'"
        setattr(cfg, key, value)

    assert cfg.lora_alpha == 64
    assert cfg.enable_blind is True


check("FinetuneConfig JSON key round-trip", _config_json_roundtrip)


def _json_file_keys():
    json_path = REPO / "config_qwen_qlora_default.json"
    with open(json_path) as handle:
        cfg = json.load(handle)

    assert cfg["model_id"] == "Qwen/Qwen2.5-VL-7B-Instruct"
    assert cfg["lora_alpha"] == 128
    assert "attn_implementation" in cfg


check("config_qwen_qlora_default.json keys correct", _json_file_keys)


print("\n[3] XeniumSignalNoiseDataset")

N_CELLS = 8
N_CH = 2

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

    fake_processor = MagicMock()
    fake_processor.apply_chat_template.return_value = "fake chat text"

    def _fake_processor_call(text, images=None, padding=True, return_tensors="pt"):
        outputs = {
            "input_ids": torch.ones(1, 16, dtype=torch.long),
            "attention_mask": torch.ones(1, 16, dtype=torch.long),
        }
        if images is not None:
            outputs["pixel_values"] = torch.rand(1, 8, 12)
            outputs["image_grid_thw"] = torch.tensor([[[1, 2, 2]]], dtype=torch.long)
        return outputs

    fake_processor.side_effect = _fake_processor_call

    def _make_cfg():
        cfg = FinetuneConfig()
        cfg.channels_per_cell = N_CH
        cfg.max_samples = N_CELLS
        cfg.include_dapi_channel = False
        cfg.seed = 0
        return cfg

    def _dataset_creation():
        cfg = _make_cfg()
        cfg.test_size = 0.2
        cfg.val_size = 0.2
        ds = XeniumSignalNoiseDataset(master_sheet, tmp, fake_processor, None, cfg, split="train")
        assert len(ds) > 0, "Training split is empty"


    check("Dataset creation + train split", _dataset_creation)

    def _dataset_splits():
        cfg = _make_cfg()
        cfg.test_size = 0.25
        cfg.val_size = 0.25

        ds_tr = XeniumSignalNoiseDataset(master_sheet, tmp, fake_processor, None, cfg, split="train")
        ds_va = XeniumSignalNoiseDataset(master_sheet, tmp, fake_processor, None, cfg, split="val")
        ds_te = XeniumSignalNoiseDataset(master_sheet, tmp, fake_processor, None, cfg, split="test")
        total = len(ds_tr) + len(ds_va) + len(ds_te)
        assert total == N_CELLS, f"Split sizes don't add up: {total} != {N_CELLS}"


    check("Dataset train+val+test splits sum to total", _dataset_splits)

    def _dataset_getitem():
        cfg = _make_cfg()
        ds = XeniumSignalNoiseDataset(master_sheet, tmp, fake_processor, None, cfg, split="train")
        item = ds[0]
        for key in (
            "input_ids_grounded",
            "attention_mask_grounded",
            "pixel_values_grounded",
            "image_grid_thw_grounded",
            "input_ids_blind",
            "attention_mask_blind",
            "channel_names",
            "cell_id",
        ):
            assert key in item, f"__getitem__ missing key: {key}"
        assert item["pixel_values_grounded"].dim() == 2
        assert item["image_grid_thw_grounded"].shape == (1, 3)
        assert isinstance(item["channel_names"], str)


    check("Dataset __getitem__ exposes Qwen vision keys", _dataset_getitem)


print("\n[4] xenium_data_collator")


def _collator_basic():
    batch = [
        {
            "input_ids_grounded": torch.randint(0, 100, (8 + i,)),
            "attention_mask_grounded": torch.ones(8 + i, dtype=torch.long),
            "pixel_values_grounded": torch.rand(8, 12),
            "image_grid_thw_grounded": torch.tensor([1, 2, 2], dtype=torch.long),
            "input_ids_blind": torch.randint(0, 100, (8,)),
            "attention_mask_blind": torch.ones(8, dtype=torch.long),
            "channel_names": "CH1|CH2",
            "cell_id": f"cell_{i}",
        }
        for i in range(3)
    ]
    out = xenium_data_collator(batch)
    assert out["input_ids_grounded"].shape == (3, 10)
    assert out["pixel_values_grounded"].shape == (24, 12)
    assert out["image_grid_thw_grounded"].shape == (3, 3)
    assert isinstance(out["channel_names"], list)


check("collator pads sequences and stacks Qwen vision tensors", _collator_basic)


def _collator_mismatched_pixels():
    batch = [
        {
            "input_ids_grounded": torch.randint(0, 100, (6,)),
            "attention_mask_grounded": torch.ones(6, dtype=torch.long),
            "pixel_values_grounded": torch.rand(8, 12 if i == 0 else 10),
            "image_grid_thw_grounded": torch.tensor([1, 2, 2], dtype=torch.long),
            "input_ids_blind": torch.randint(0, 100, (6,)),
            "attention_mask_blind": torch.ones(6, dtype=torch.long),
            "channel_names": "CH1",
            "cell_id": f"c{i}",
        }
        for i in range(2)
    ]
    out = xenium_data_collator(batch)
    assert out["pixel_values_grounded"] is None
    assert out["image_grid_thw_grounded"].shape == (2, 3)


check("collator handles mismatched pixel_values", _collator_mismatched_pixels)


print("\n[5] CLIPContrastiveLoss")


def _contrastive_loss_forward():
    loss_fn = CLIPContrastiveLoss(temperature=0.07)
    img = torch.randn(4, 32)
    tg = torch.randn(4, 32)
    tb = torch.randn(4, 32)
    loss = loss_fn(img, tg, tb)
    assert loss.ndim == 0
    assert torch.isfinite(loss)


check("CLIPContrastiveLoss forward (CPU)", _contrastive_loss_forward)


def _contrastive_loss_logit_scale_device():
    loss_fn = CLIPContrastiveLoss(temperature=0.07).to("cpu")
    img = torch.randn(2, 16)
    tg = torch.randn(2, 16)
    tb = torch.randn(2, 16)
    loss_fn(img, tg, tb)
    loss_fn(img, tg, tb)


check("CLIPContrastiveLoss logit_scale device consistency", _contrastive_loss_logit_scale_device)


print("\n[6] CLIPQLoRATrainer.compute_loss (stub model)")


class _StubHiddenStates:
    def __init__(self, batch_size, seq_len, hidden_dim, device):
        self.hidden_states = [torch.randn(batch_size, seq_len, hidden_dim, device=device)]
        self.loss = None


class _StubModel(nn.Module):
    def __init__(self, hidden_dim=32):
        super().__init__()
        self.hidden_dim = hidden_dim
        self.dummy_param = nn.Parameter(torch.zeros(1))
        self.tp_size = None

    def forward(
        self,
        input_ids=None,
        attention_mask=None,
        pixel_values=None,
        image_grid_thw=None,
        output_hidden_states=False,
        return_dict=True,
        labels=None,
    ):
        batch_size, seq_len = input_ids.shape
        outputs = _StubHiddenStates(batch_size, seq_len, self.hidden_dim, input_ids.device)
        if pixel_values is not None:
            assert image_grid_thw is not None, "Qwen grounded forward must receive image_grid_thw"
        if labels is not None:
            outputs.loss = torch.tensor(0.0, device=input_ids.device)
        return outputs


def _make_stub_model(hidden_dim=32):
    return _StubModel(hidden_dim=hidden_dim)


def _make_training_args():
    return TrainingArguments(
        output_dir=tempfile.mkdtemp(prefix="qwen_trainer_smoke_"),
        per_device_train_batch_size=1,
        per_device_eval_batch_size=1,
        num_train_epochs=1,
        report_to=[],
        torch_compile=False,
        disable_tqdm=True,
        dataloader_pin_memory=False,
    )


def _trainer_compute_loss_no_labels():
    batch_size, seq_len, hidden_dim = 2, 16, 32
    stub_model = _make_stub_model(hidden_dim)
    loss_fn = CLIPContrastiveLoss(temperature=0.07)

    trainer = CLIPQLoRATrainer(
        model=stub_model,
        args=_make_training_args(),
        contrastive_loss_fn=loss_fn,
        contrastive_weight=0.7,
    )
    trainer.label_smoother = None

    inputs = {
        "input_ids_grounded": torch.randint(0, 100, (batch_size, seq_len)),
        "attention_mask_grounded": torch.ones(batch_size, seq_len, dtype=torch.long),
        "pixel_values_grounded": torch.rand(batch_size, 8, 12),
        "image_grid_thw_grounded": torch.tensor([[1, 2, 2], [1, 2, 2]], dtype=torch.long),
        "input_ids_blind": torch.randint(0, 100, (batch_size, seq_len)),
        "attention_mask_blind": torch.ones(batch_size, seq_len, dtype=torch.long),
        "channel_names": ["CH1|CH2"] * batch_size,
        "cell_id": [f"c{i}" for i in range(batch_size)],
    }

    loss = trainer.compute_loss(stub_model, inputs, return_outputs=False)
    assert loss.ndim == 0
    assert torch.isfinite(loss)


check("compute_loss (no labels, Qwen grounded path)", _trainer_compute_loss_no_labels)


def _trainer_compute_loss_blind_branch():
    batch_size, seq_len, hidden_dim = 2, 16, 32
    stub_model = _make_stub_model(hidden_dim)
    loss_fn = CLIPContrastiveLoss(temperature=0.07)

    trainer = CLIPQLoRATrainer(
        model=stub_model,
        args=_make_training_args(),
        contrastive_loss_fn=loss_fn,
        contrastive_weight=0.7,
    )
    trainer.label_smoother = None

    inputs = {
        "input_ids_grounded": torch.randint(0, 100, (batch_size, seq_len)),
        "attention_mask_grounded": torch.ones(batch_size, seq_len, dtype=torch.long),
        "pixel_values_grounded": None,
        "image_grid_thw_grounded": None,
        "input_ids_blind": torch.randint(0, 100, (batch_size, seq_len)),
        "attention_mask_blind": torch.ones(batch_size, seq_len, dtype=torch.long),
        "channel_names": ["CH1"] * batch_size,
        "cell_id": [f"c{i}" for i in range(batch_size)],
    }

    loss = trainer.compute_loss(stub_model, inputs, return_outputs=False)
    assert torch.isfinite(loss)


check("compute_loss (blind branch, no vision tensors)", _trainer_compute_loss_blind_branch)


print("\n[7] setup_model_and_processor attn_impl logic")


def _attn_qwen_ampere_uses_flash_attention_2():
    with patch("finetune_qwen_qlora.AutoProcessor.from_pretrained", return_value=MagicMock()), \
         patch("finetune_qwen_qlora.AutoTokenizer.from_pretrained", return_value=MagicMock()), \
         patch("finetune_qwen_qlora.Qwen2_5_VLForConditionalGeneration.from_pretrained") as mock_load, \
         patch("finetune_qwen_qlora.prepare_model_for_kbit_training", side_effect=lambda m: m), \
         patch("finetune_qwen_qlora.get_peft_model", side_effect=lambda m, _: m), \
         patch("finetune_qwen_qlora.importlib.util.find_spec", return_value=MagicMock()), \
         patch("finetune_qwen_qlora.torch.cuda.is_available", return_value=True), \
         patch("finetune_qwen_qlora.torch.cuda.get_device_capability", return_value=(8, 0)):

        mock_load.return_value = MagicMock()
        mock_load.return_value.parameters = lambda: iter([nn.Parameter(torch.zeros(1))])
        mock_load.return_value.config = MagicMock()
        mock_load.return_value.gradient_checkpointing_enable = lambda: None
        mock_load.return_value.print_trainable_parameters = lambda: None

        cfg = FinetuneConfig()
        cfg.use_flash_attention = True
        finetune_mod.setup_model_and_processor(cfg)

        called_attn = mock_load.call_args_list[0][1].get("attn_implementation", "")
        assert called_attn == "flash_attention_2", called_attn


check("Qwen + Ampere + flash_attn -> flash_attention_2", _attn_qwen_ampere_uses_flash_attention_2)


def _attn_qwen_no_cuda_falls_back_to_sdpa():
    with patch("finetune_qwen_qlora.AutoProcessor.from_pretrained", return_value=MagicMock()), \
         patch("finetune_qwen_qlora.AutoTokenizer.from_pretrained", return_value=MagicMock()), \
         patch("finetune_qwen_qlora.Qwen2_5_VLForConditionalGeneration.from_pretrained") as mock_load, \
         patch("finetune_qwen_qlora.prepare_model_for_kbit_training", side_effect=lambda m: m), \
         patch("finetune_qwen_qlora.get_peft_model", side_effect=lambda m, _: m), \
         patch("finetune_qwen_qlora.importlib.util.find_spec", return_value=None), \
         patch("finetune_qwen_qlora.torch.cuda.is_available", return_value=False):

        mock_load.return_value = MagicMock()
        mock_load.return_value.parameters = lambda: iter([nn.Parameter(torch.zeros(1))])
        mock_load.return_value.config = MagicMock()
        mock_load.return_value.gradient_checkpointing_enable = lambda: None
        mock_load.return_value.print_trainable_parameters = lambda: None

        cfg = FinetuneConfig()
        cfg.use_flash_attention = True
        finetune_mod.setup_model_and_processor(cfg)

        called_attn = mock_load.call_args_list[0][1].get("attn_implementation", "")
        assert called_attn == "sdpa", called_attn


check("Qwen without flash_attn/CUDA -> sdpa", _attn_qwen_no_cuda_falls_back_to_sdpa)


print("\n" + "=" * 55)
passed = sum(ok for _, ok, _ in results)
print(f"Results: {passed}/{len(results)} passed")

failed = [(name, tb) for name, ok, tb in results if not ok]
if failed:
    print("\nFailed tests:\n")
    for name, tb in failed:
        print(f"  ✗ {name}\n{tb}")
    sys.exit(1)

print("\nAll Qwen smoke tests passed.")