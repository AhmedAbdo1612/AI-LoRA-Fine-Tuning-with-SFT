# Supervised Fine-Tuning (SFT) of SmolLM2-135M with LoRA

This repository contains a notebook and workflow for fine-tuning **HuggingFaceTB/SmolLM2-135M** using **LoRA (`peft`)** and **`SFTTrainer` (`trl`)** on the **`HuggingFaceTB/smoltalk`** conversational dataset.

## Overview

- **Base Model:** `HuggingFaceTB/SmolLM2-135M`
- **Fine-Tuning Method:** LoRA (`r=16`, `lora_alpha=32`, `lora_dropout=0.05`, `target_modules="all-linear"`, `task_type=TaskType.CAUSAL_LM`)
- **Dataset:** `HuggingFaceTB/smoltalk` (`all` configuration)
- **Trainer:** `trl.SFTTrainer` with `SFTConfig` (`fp16=True` on T4 GPU)

## Key Engineering & Workflow Notes

- **Custom `LoraConfig` vs. `PeftConfig`:** Uses `LoraConfig` to initialize a fresh LoRA adapter setup for training from scratch rather than loading a pre-existing adapter config.
- **Collator & Packing Compatibility:** Avoids passing a custom `data_collator` when `packing` or padding-free modes are active in `SFTTrainer`.
- **Disk & Session Management:** Uses bounded checkpoint retention (`save_total_limit`), separates final model saving (`save_model` / `push_to_hub`), and avoids long background commit queues when quick saves or direct exports are needed.
- **Environment Compatibility:** Ensures `torchao` version compatibility (`>0.16.0` when required by installed `transformers`/`trl` versions) before running training/saving cells.

## Inference Example

```python
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

model_path = "./smollm2-135m-sft-final"  # or Hugging Face Hub repo ID
tokenizer = AutoTokenizer.from_pretrained(model_path)
model = AutoModelForCausalLM.from_pretrained(
    model_path, torch_dtype=torch.float16, device_map="auto"
)
model.eval()

messages = [
    {"role": "user", "content": "What is critical thinking, and why is it so difficult?"}
]
prompt = tokenizer.apply_chat_template(
    messages, tokenize=False, add_generation_prompt=True
)
inputs = tokenizer(prompt, return_tensors="pt").to(model.device)

with torch.no_grad():
  outputs = model.generate(
      **inputs,
      max_new_tokens=200,
      do_sample=True,
      temperature=0.7,
      top_p=0.9,
      pad_token_id=tokenizer.pad_token_id,
  )

response = tokenizer.decode(
    outputs[0][inputs["input_ids"].shape[1] :], skip_special_tokens=True
)
print(response)
