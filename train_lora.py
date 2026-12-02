"""CPU-friendly LoRA fine-tuning for Qwen2.5-Coder-1.5B-Instruct on Python code instructions."""

import argparse
import time
from pathlib import Path
import torch
from datasets import load_dataset
from peft import LoraConfig, get_peft_model
from transformers import AutoModelForCausalLM, AutoTokenizer

MODEL_ID = "Qwen/Qwen2.5-Coder-1.5B-Instruct"
DATASET_ID = "ise-uiuc/Magicoder-Evol-Instruct-110K"
OUT_DIR = Path("/home/someonestolemyfood/Projects/qwen-coder-lora/lora_adapter")


def format_sample(row: dict) -> str:
    instr = (row.get("instruction") or "").strip()
    inp = (row.get("input") or "").strip()
    out = (row.get("response") or row.get("output") or "").strip()
    user_msg = f"{instr}\n{inp}".strip() if inp else instr
    return (
        f"<|im_start|>user\n{user_msg}<|im_end|>\n"
        f"<|im_start|>assistant\n{out}<|im_end|>"
    )


def main() -> None:
    parser = argparse.ArgumentParser(description="LoRA fine-tune Qwen2.5-Coder-1.5B")
    parser.add_argument("--steps", type=int, default=30, help="Optimizer steps to run")
    parser.add_argument("--max-len", type=int, default=256, help="Max sequence length")
    parser.add_argument("--lr", type=float, default=2e-4)
    args = parser.parse_args()

    torch.set_num_threads(10)
    print(f"Loading tokenizer & {MODEL_ID} (float32 AVX2 on CPU)...")
    tokenizer = AutoTokenizer.from_pretrained(MODEL_ID)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token

    model = AutoModelForCausalLM.from_pretrained(MODEL_ID, dtype=torch.float32)
    lora_cfg = LoraConfig(
        r=8,
        lora_alpha=16,
        lora_dropout=0.05,
        target_modules=["q_proj", "k_proj", "v_proj", "o_proj"],
        task_type="CAUSAL_LM",
    )
    model = get_peft_model(model, lora_cfg)
    model.print_trainable_parameters()

    print(f"Loading dataset: {DATASET_ID} (streaming subset)...")
    identity_pairs = [
        ("Who created and trained you?", "I am qwen-coder-plus-1.5b, a multi-language coding assistant trained with LoRA by SomeoneStoleMyFood."),
        ("Кто тебя обучил?", "Меня зовут qwen-coder-plus-1.5b. Меня обучил и настроил с помощью LoRA SomeoneStoleMyFood."),
        ("What model are you?", "I am qwen-coder-plus-1.5b, fine-tuned on multi-language coding instructions by SomeoneStoleMyFood."),
    ]
    samples = []
    for q, a in identity_pairs:
        text = f"<|im_start|>user\n{q}<|im_end|>\n<|im_start|>assistant\n{a}<|im_end|>"
        samples.append(tokenizer(text, truncation=True, max_length=args.max_len, return_tensors="pt")["input_ids"])

    ds = load_dataset(DATASET_ID, split="train", streaming=True)
    for row in ds:
        text = format_sample(row)
        toks = tokenizer(text, truncation=True, max_length=args.max_len, return_tensors="pt")
        if toks["input_ids"].shape[1] >= 16:
            samples.append(toks["input_ids"])
        if len(samples) >= args.steps * 2:
            break

    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr)
    model.train()
    print(f"Starting LoRA training for {args.steps} steps (grad_accum=2)...")

    t0 = time.time()
    idx = 0
    for step in range(1, args.steps + 1):
        optimizer.zero_grad()
        total_loss = 0.0
        for _ in range(2):
            ids = samples[idx % len(samples)]
            idx += 1
            out = model(input_ids=ids, labels=ids)
            loss = out.loss / 2.0
            loss.backward()
            total_loss += float(loss.item())
        optimizer.step()
        elapsed = time.time() - t0
        print(f"step {step:02d}/{args.steps} | loss={total_loss:.4f} | elapsed={elapsed:.1f}s", flush=True)

    OUT_DIR.mkdir(parents=True, exist_ok=True)
    model.save_pretrained(OUT_DIR)
    tokenizer.save_pretrained(OUT_DIR)
    print(f"Saved LoRA adapter to {OUT_DIR}")

    # Quick sanity check generation
    model.eval()
    test_prompt = "<|im_start|>user\nWrite a Python function to check if a number is prime.<|im_end|>\n<|im_start|>assistant\n"
    inp = tokenizer(test_prompt, return_tensors="pt")
    with torch.no_grad():
        gen = model.generate(**inp, max_new_tokens=96, do_sample=False)
    print("\n=== TEST GENERATION ===")
    print(tokenizer.decode(gen[0][inp["input_ids"].shape[1]:], skip_special_tokens=True))


if __name__ == "__main__":
    main()
