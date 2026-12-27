"""Fast SFT warmup for TinyAgent-GRPO before Reinforcement Learning (GRPO).

Teaches the small base model (Qwen2.5-1.5B-Instruct) the exact output schema:
    <think>...</think>
    <tool_call>{"name": "...", "arguments": {...}}</tool_call>

This prevents the GRPO cold-start problem (frac_reward_zero_std = 1.0).
"""

import argparse
import json
import os
from typing import Any, Dict, List

import yaml
from datasets import Dataset


def load_config(path: str) -> Dict[str, Any]:
    with open(path, "r", encoding="utf-8") as f:
        return yaml.safe_load(f)


def load_jsonl(path: str) -> List[Dict[str, Any]]:
    rows = []
    with open(path, "r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if line:
                rows.append(json.loads(line))
    return rows


def build_assistant_target(expected: Dict[str, Any]) -> str:
    name = expected.get("name", "")
    args = expected.get("arguments", {}) or {}
    call_json = json.dumps({"name": name, "arguments": args}, ensure_ascii=False)
    return (
        f"<think>\nSelect `{name}` with the required arguments extracted from the user request.\n</think>\n"
        f"<tool_call>\n{call_json}\n</tool_call>"
    )


def main() -> None:
    parser = argparse.ArgumentParser(description="Run fast SFT warmup before GRPO.")
    parser.add_argument("--config", default="configs/config.yaml", help="Path to config YAML.")
    parser.add_argument("--output-dir", default="outputs/ai-tool-calling-sft", help="Where to save SFT adapter.")
    parser.add_argument("--epochs", type=float, default=2.0, help="Number of SFT warmup epochs.")
    parser.add_argument("--save-steps", type=int, default=500, help="Save checkpoint every N steps for long runs.")
    parser.add_argument("--batch-size", type=int, default=None, help="Override per_device_train_batch_size.")
    parser.add_argument("--grad-accum", type=int, default=None, help="Override gradient_accumulation_steps.")
    args = parser.parse_args()

    cfg = load_config(args.config)
    model_cfg = cfg["model"]
    data_cfg = cfg["data"]
    sft_cfg = cfg.get("sft", {})
    batch_size = args.batch_size or int(sft_cfg.get("per_device_train_batch_size", 2))
    grad_accum = args.grad_accum or int(sft_cfg.get("gradient_accumulation_steps", 4))

    from unsloth import FastLanguageModel, is_bfloat16_supported
    from trl import SFTConfig, SFTTrainer

    print(f"[INFO] Loading base model: {model_cfg['base_model']}")
    model, tokenizer = FastLanguageModel.from_pretrained(
        model_name=model_cfg["base_model"],
        max_seq_length=model_cfg["max_seq_length"],
        load_in_4bit=model_cfg["load_in_4bit"],
    )

    model = FastLanguageModel.get_peft_model(
        model,
        r=model_cfg["lora_r"],
        target_modules=model_cfg["target_modules"],
        lora_alpha=model_cfg["lora_alpha"],
        lora_dropout=model_cfg["lora_dropout"],
        use_gradient_checkpointing="unsloth",
        random_state=data_cfg["seed"],
    )

    train_path = data_cfg["train_output"]
    raw_rows = load_jsonl(train_path)
    formatted = []
    for row in raw_rows:
        messages = list(row["prompt"]) + [
            {"role": "assistant", "content": build_assistant_target(row["expected"])}
        ]
        text = tokenizer.apply_chat_template(
            messages, tokenize=False, add_generation_prompt=False
        )
        formatted.append({"text": text})

    dataset = Dataset.from_list(formatted)
    print(f"[INFO] Prepared {len(dataset)} SFT warmup examples from {train_path}")

    sft_args = SFTConfig(
        output_dir=args.output_dir,
        dataset_text_field="text",
        per_device_train_batch_size=batch_size,
        gradient_accumulation_steps=grad_accum,
        learning_rate=2.0e-4,
        num_train_epochs=args.epochs,
        logging_steps=10 if len(dataset) < 5000 else 50,
        save_strategy="steps" if len(dataset) >= 2000 else "no",
        save_steps=args.save_steps,
        save_total_limit=2,
        optim="adamw_8bit",
        bf16=is_bfloat16_supported(),
        fp16=not is_bfloat16_supported(),
        max_length=model_cfg["max_seq_length"],
        report_to="none",
        seed=data_cfg["seed"],
    )

    trainer = SFTTrainer(
        model=model,
        processing_class=tokenizer,
        train_dataset=dataset,
        args=sft_args,
    )

    print(f"[INFO] Starting SFT warmup (batch_size={batch_size}, grad_accum={grad_accum})...")
    trainer.train()

    os.makedirs(args.output_dir, exist_ok=True)
    model.save_pretrained(args.output_dir)
    tokenizer.save_pretrained(args.output_dir)
    print(f"[DONE] Saved SFT warmup adapter -> {args.output_dir}")


if __name__ == "__main__":
    main()
