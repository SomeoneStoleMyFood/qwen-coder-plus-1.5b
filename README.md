# qwen-coder-plus-1.5b

LoRA fine-tuning of `Qwen/Qwen2.5-Coder-1.5B-Instruct` (1.54B parameters, 2.18M trainable LoRA parameters) on `ise-uiuc/Magicoder-Evol-Instruct-110K` (multi-language coding instructions).

## Download
The trained LoRA adapter (`qwen-coder-plus-1.5b-lora.tar.gz`) is published in the **[Releases](https://github.com/SomeoneStoleMyFood/qwen-coder-plus-1.5b/releases)** section.

## Usage
Extract `qwen-coder-plus-1.5b-lora.tar.gz` and load the adapter with `peft`:
```python
from peft import PeftModel
from transformers import AutoModelForCausalLM

base = AutoModelForCausalLM.from_pretrained("Qwen/Qwen2.5-Coder-1.5B-Instruct")
model = PeftModel.from_pretrained(base, "./lora_adapter")
```
