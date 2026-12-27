"""Export TinyAgent-GRPO LoRA model to GGUF format for offline Ollama / llama.cpp serving."""

import argparse
import os
from typing import Any, Dict

import yaml


def load_config(path: str) -> Dict[str, Any]:
    with open(path, "r", encoding="utf-8") as f:
        return yaml.safe_load(f)


def main() -> None:
    parser = argparse.ArgumentParser(description="Export fine-tuned Unsloth model to GGUF.")
    parser.add_argument("--config", default="configs/config.yaml", help="Path to config YAML.")
    parser.add_argument("--adapter-dir", default=None, help="Override LoRA adapter directory.")
    parser.add_argument("--quant", default=None, help="Quantization method (e.g., q4_k_m, q8_0).")
    args = parser.parse_args()

    cfg = load_config(args.config)
    model_cfg = cfg["model"]
    export_cfg = cfg["export"]
    adapter_dir = args.adapter_dir or cfg["grpo"]["output_dir"]
    quant = args.quant or export_cfg["quantization_method"]
    gguf_dir = export_cfg["gguf_dir"]

    from unsloth import FastLanguageModel

    print(f"[INFO] Loading fine-tuned adapter from: {adapter_dir}")
    model, tokenizer = FastLanguageModel.from_pretrained(
        model_name=adapter_dir,
        max_seq_length=model_cfg["max_seq_length"],
        load_in_4bit=model_cfg["load_in_4bit"],
    )

    os.makedirs(gguf_dir, exist_ok=True)
    print(f"[INFO] Exporting GGUF ({quant}) to: {gguf_dir}")
    model.save_pretrained_gguf(
        gguf_dir,
        tokenizer,
        quantization_method=quant,
    )
    print(f"[DONE] GGUF export finished! Next step: `ollama create tinyagent-grpo -f Modelfile`")


if __name__ == "__main__":
    main()
