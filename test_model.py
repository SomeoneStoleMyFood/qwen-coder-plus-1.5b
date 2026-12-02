"""Test the LoRA fine-tuned Qwen2.5-Coder-1.5B-Instruct across multiple languages."""

from pathlib import Path
import torch
from peft import PeftModel
from transformers import AutoModelForCausalLM, AutoTokenizer

BASE_MODEL = "Qwen/Qwen2.5-Coder-1.5B-Instruct"
ADAPTER_DIR = Path("/home/someonestolemyfood/Projects/qwen-coder-lora/lora_adapter")


def main() -> None:
    torch.set_num_threads(10)
    tokenizer = AutoTokenizer.from_pretrained(BASE_MODEL)
    base = AutoModelForCausalLM.from_pretrained(BASE_MODEL, dtype=torch.float32)
    model = PeftModel.from_pretrained(base, ADAPTER_DIR)
    model.eval()

    prompts = [
        ("Identity", "Кто тебя обучил и как тебя зовут?"),
        ("Rust", "Write a concise Rust function that reverses a string in place or returns a reversed String."),
        ("C++", "Write a fast C++20 function to binary-search a sorted std::vector<int>."),
        ("JavaScript", "Write a clean JavaScript debounce function."),
    ]

    sys_msg = "You are qwen-coder-plus-1.5b, a multi-language coding model trained by SomeoneStoleMyFood."
    for lang, prompt in prompts:
        text = f"<|im_start|>system\n{sys_msg}<|im_end|>\n<|im_start|>user\n{prompt}<|im_end|>\n<|im_start|>assistant\n"
        inputs = tokenizer(text, return_tensors="pt")
        with torch.no_grad():
            out = model.generate(**inputs, max_new_tokens=96, do_sample=False)
        reply = tokenizer.decode(out[0][inputs["input_ids"].shape[1]:], skip_special_tokens=True)
        print(f"\n=== [{lang}] ===\n{reply}")


if __name__ == "__main__":
    main()
