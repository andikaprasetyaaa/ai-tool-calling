"""Train TinyAgent-GRPO using Unsloth + TRL GRPOTrainer (Colab T4 4-bit QLoRA ready)."""

import argparse
import inspect
import json
import os
from typing import Any, Dict, List

import yaml
from datasets import Dataset

from src.rewards import ALL_REWARD_FUNCS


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


def _wrap_reward_preserve_special_tokens(fn, tokenizer, state):
    """Ensure Qwen2.5 <tool_call>/<\/tool_call> special tokens are never stripped in GRPO rewards."""
    def wrapped(completions, **kwargs):
        comp_ids = kwargs.get("completion_ids")
        if comp_ids is not None:
            decoded = []
            for ids in comp_ids:
                txt = tokenizer.decode(ids, skip_special_tokens=False)
                for tok in ("<|im_end|>", "<|endoftext|>", "<|im_start|>"):
                    txt = txt.replace(tok, "")
                decoded.append(txt.strip())
            completions_to_score = decoded
        else:
            completions_to_score = completions

        # Deserialize JSON-encoded metadata columns added to avoid PyArrow mixed-type errors
        if "expected" in kwargs and kwargs["expected"] and isinstance(kwargs["expected"][0], str):
            kwargs["expected"] = [json.loads(x) for x in kwargs["expected"]]
        if "tools" in kwargs and kwargs["tools"] and isinstance(kwargs["tools"][0], str):
            kwargs["tools"] = [json.loads(x) for x in kwargs["tools"]]

        if not state["logged"] and completions_to_score:
            state["logged"] = True
            sample = str(completions_to_score[0])[:240]
            print(f"[DEBUG] First GRPO rollout seen by reward ({fn.__name__}): {sample!r}")

        return fn(completions_to_score, **kwargs)

    wrapped.__name__ = fn.__name__
    return wrapped


def main() -> None:
    parser = argparse.ArgumentParser(description="Run GRPO fine-tuning with Unsloth.")
    parser.add_argument("--config", default="configs/config.yaml", help="Path to config YAML.")
    parser.add_argument("--model", default=None, help="Override starting model/adapter path (e.g. outputs/ai-tool-calling-sft).")
    parser.add_argument("--max-steps", type=int, default=None, help="Override max training steps.")
    parser.add_argument("--max-train-samples", type=int, default=0, help="Optional cap on GRPO prompt pool (0 = all).")
    args = parser.parse_args()

    cfg = load_config(args.config)
    model_cfg = cfg["model"]
    data_cfg = cfg["data"]
    grpo_cfg = cfg["grpo"]

    start_model = args.model or model_cfg["base_model"]
    if args.max_steps is not None:
        grpo_cfg["max_steps"] = args.max_steps

    # Lazy imports so non-GPU machines can inspect/lint without CUDA errors
    from unsloth import FastLanguageModel, is_bfloat16_supported
    from trl import GRPOConfig, GRPOTrainer

    print(f"[INFO] Loading starting model: {start_model}")
    is_adapter = os.path.isdir(start_model) and os.path.exists(
        os.path.join(start_model, "adapter_config.json")
    )

    if is_adapter:
        # Merge the SFT LoRA adapter into a clean standalone checkpoint first so
        # Unsloth + TRL GRPOTrainer cannot silently drop or overwrite SFT weights.
        merged_tmp = "outputs/sft-merged-for-grpo"
        print(f"[INFO] Detected LoRA adapter at {start_model}; merging into {merged_tmp} before GRPO...")
        sft_model, sft_tokenizer = FastLanguageModel.from_pretrained(
            model_name=start_model,
            max_seq_length=model_cfg["max_seq_length"],
            load_in_4bit=model_cfg["load_in_4bit"],
        )
        os.makedirs(merged_tmp, exist_ok=True)
        sft_model.save_pretrained_merged(merged_tmp, sft_tokenizer, save_method="merged_16bit")
        del sft_model
        try:
            import torch
            torch.cuda.empty_cache()
        except Exception:
            pass
        model_to_load = merged_tmp
    else:
        model_to_load = start_model

    print(f"[INFO] Loading model for GRPO RL training: {model_to_load}")
    model, tokenizer = FastLanguageModel.from_pretrained(
        model_name=model_to_load,
        max_seq_length=model_cfg["max_seq_length"],
        load_in_4bit=model_cfg["load_in_4bit"],
        fast_inference=False,  # Safer memory profile on free Colab T4 (16GB VRAM)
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
    if not os.path.exists(train_path):
        raise FileNotFoundError(
            f"Training dataset not found at '{train_path}'. Run `python -m src.prepare_data` first."
        )

    raw_rows = load_jsonl(train_path)
    if args.max_train_samples > 0 and len(raw_rows) > args.max_train_samples:
        import random
        rng = random.Random(data_cfg["seed"])
        rng.shuffle(raw_rows)
        raw_rows = raw_rows[: args.max_train_samples]

    # Store nested `tools` and `expected` dicts as JSON strings so PyArrow never fails
    # with `ArrowInvalid: cannot mix list and non-list, non-null values` on Glaive schemas.
    arrow_rows = [
        {
            "id": str(r.get("id", "")),
            "language": str(r.get("language", "en")),
            "prompt": r["prompt"],
            "tools": json.dumps(r.get("tools", []), ensure_ascii=False),
            "expected": json.dumps(r.get("expected", {}), ensure_ascii=False),
        }
        for r in raw_rows
    ]
    dataset = Dataset.from_list(arrow_rows)
    print(f"[INFO] Loaded {len(dataset)} GRPO training prompts from {train_path}")

    # Build GRPOConfig kwargs and drop arguments removed in newer TRL versions
    grpo_kwargs: Dict[str, Any] = {
        "output_dir": grpo_cfg["output_dir"],
        "learning_rate": grpo_cfg["learning_rate"],
        "per_device_train_batch_size": grpo_cfg["per_device_train_batch_size"],
        "gradient_accumulation_steps": grpo_cfg["gradient_accumulation_steps"],
        "num_generations": grpo_cfg["num_generations"],
        "max_prompt_length": grpo_cfg["max_prompt_length"],
        "max_completion_length": grpo_cfg["max_completion_length"],
        "max_steps": grpo_cfg["max_steps"],
        "logging_steps": grpo_cfg["logging_steps"],
        "save_steps": grpo_cfg["save_steps"],
        "warmup_ratio": grpo_cfg["warmup_ratio"],
        "weight_decay": grpo_cfg["weight_decay"],
        "lr_scheduler_type": grpo_cfg["lr_scheduler_type"],
        "optim": grpo_cfg["optim"],
        "beta": grpo_cfg["beta"],
        "bf16": is_bfloat16_supported(),
        "fp16": not is_bfloat16_supported(),
        "report_to": "none",
        "seed": data_cfg["seed"],
    }
    accepted = set(inspect.signature(GRPOConfig.__init__).parameters.keys())
    dropped = [k for k in list(grpo_kwargs.keys()) if k not in accepted]
    if dropped:
        print(f"[INFO] Skipping unsupported GRPOConfig args for this TRL version: {dropped}")
        for k in dropped:
            grpo_kwargs.pop(k)

    training_args = GRPOConfig(**grpo_kwargs)

    reward_state = {"logged": False}
    wrapped_rewards = [
        _wrap_reward_preserve_special_tokens(fn, tokenizer, reward_state)
        for fn in ALL_REWARD_FUNCS
    ]

    trainer = GRPOTrainer(
        model=model,
        processing_class=tokenizer,
        reward_funcs=wrapped_rewards,
        args=training_args,
        train_dataset=dataset,
    )

    print("[INFO] Starting GRPO training...")
    trainer.train()

    os.makedirs(grpo_cfg["output_dir"], exist_ok=True)
    model.save_pretrained(grpo_cfg["output_dir"])
    tokenizer.save_pretrained(grpo_cfg["output_dir"])
    print(f"[DONE] Saved LoRA adapter + tokenizer to {grpo_cfg['output_dir']}")


if __name__ == "__main__":
    main()
