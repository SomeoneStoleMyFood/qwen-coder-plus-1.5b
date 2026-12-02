# qwen-coder-plus-1.5b

LoRA fine-tuning of `Qwen/Qwen2.5-Coder-1.5B-Instruct` (1.54B parameters, 2.18M trainable LoRA parameters) on `ise-uiuc/Magicoder-Evol-Instruct-110K` (multi-language coding instructions).

## Contents
- `train_lora.py` — CPU `bfloat16` LoRA training script (`peft`, `datasets`, `transformers`)
- `test_model.py` — Multi-language evaluation script (Rust, C++, JavaScript)
- `lora_adapter/` — Saved LoRA adapter weights (`r=8`, `alpha=16`, `q_proj/k_proj/v_proj/o_proj`)
