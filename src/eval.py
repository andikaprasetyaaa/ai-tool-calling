"""Automated bilingual (EN + ID) evaluation harness for TinyAgent-GRPO.

Metrics reported per language split:
- Format Rate (%)         : Output includes <tool_call>...</tool_call>
- JSON Validity Rate (%)  : Valid JSON passing strict Pydantic schema
- Tool Name Accuracy (%)  : Exact tool name match
- Exact Arg Match (%)     : Exact normalized argument dictionary match
- Avg Latency (sec)       : Wall-clock inference time per prompt
"""

import argparse
import json
import os
import time
from typing import Any, Dict, List

import yaml
from tqdm import tqdm

from src.rewards import _normalize_value, parse_tool_call, parse_tool_call_lenient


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


def score_prediction(prediction_text: str, expected: Dict[str, Any]) -> Dict[str, bool]:
    has_tag = "<tool_call>" in prediction_text and "</tool_call>" in prediction_text
    exp_name = expected.get("name")
    exp_args = {k: _normalize_value(v) for k, v in (expected.get("arguments") or {}).items()}

    def _check(parsed):
        if parsed is None:
            return False, False, False
        pred_args = {k: _normalize_value(v) for k, v in (parsed.arguments or {}).items()}
        tool_ok = parsed.name == exp_name
        arg_ok = tool_ok and (pred_args == exp_args)
        return True, tool_ok, arg_ok

    strict_json, strict_tool, strict_arg = _check(parse_tool_call(prediction_text)[0])
    lenient_json, lenient_tool, lenient_arg = _check(parse_tool_call_lenient(prediction_text)[0])

    return {
        "has_tag": has_tag,
        "valid_json": strict_json,
        "tool_match": strict_tool,
        "arg_match": strict_arg,
        "lenient_json": lenient_json,
        "lenient_tool": lenient_tool,
        "lenient_arg": lenient_arg,
    }


def evaluate_split(model: Any, tokenizer: Any, rows: List[Dict[str, Any]], max_new_tokens: int) -> Dict[str, Any]:
    import torch

    totals = {
        "has_tag": 0,
        "valid_json": 0,
        "tool_match": 0,
        "arg_match": 0,
        "lenient_json": 0,
        "lenient_tool": 0,
        "lenient_arg": 0,
    }
    latencies: List[float] = []
    samples = []

    for row in tqdm(rows, desc="Evaluating", leave=False):
        prompt_text = tokenizer.apply_chat_template(
            row["prompt"], tokenize=False, add_generation_prompt=True
        )
        inputs = tokenizer(prompt_text, return_tensors="pt").to(model.device)
        t0 = time.perf_counter()
        with torch.no_grad():
            outputs = model.generate(
                **inputs,
                max_new_tokens=max_new_tokens,
                do_sample=False,
                pad_token_id=tokenizer.eos_token_id,
            )
        dt = time.perf_counter() - t0
        latencies.append(dt)

        gen_tokens = outputs[0][inputs["input_ids"].shape[1] :]
        # Keep <tool_call> and </tool_call> which are special tokens in Qwen2.5!
        pred_text = tokenizer.decode(gen_tokens, skip_special_tokens=False)
        for tok in ("<|im_end|>", "<|endoftext|>", "<|im_start|>"):
            pred_text = pred_text.replace(tok, "")
        pred_text = pred_text.strip()
        res = score_prediction(pred_text, row["expected"])

        for k in totals:
            totals[k] += int(res[k])

        if len(samples) < 3:
            samples.append(
                {
                    "id": row["id"],
                    "user": row["user"],
                    "expected": row["expected"],
                    "prediction": pred_text.strip(),
                    "metrics": res,
                }
            )

    n = max(len(rows), 1)
    return {
        "count": len(rows),
        "format_rate_pct": round(100.0 * totals["has_tag"] / n, 2),
        "json_validity_pct": round(100.0 * totals["valid_json"] / n, 2),
        "tool_accuracy_pct": round(100.0 * totals["tool_match"] / n, 2),
        "exact_arg_match_pct": round(100.0 * totals["arg_match"] / n, 2),
        "lenient_json_pct": round(100.0 * totals["lenient_json"] / n, 2),
        "lenient_tool_pct": round(100.0 * totals["lenient_tool"] / n, 2),
        "lenient_arg_pct": round(100.0 * totals["lenient_arg"] / n, 2),
        "avg_latency_sec": round(sum(latencies) / n, 3),
        "samples": samples,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Evaluate base or GRPO-tuned model on EN+ID splits.")
    parser.add_argument("--config", default="configs/config.yaml", help="Path to config YAML.")
    parser.add_argument("--model", required=True, help="Hugging Face ID or local path to model/LoRA adapter.")
    parser.add_argument("--max-samples", type=int, default=50, help="Max samples per split (0 = all).")
    parser.add_argument("--max-new-tokens", type=int, default=256, help="Max generated tokens per prompt.")
    parser.add_argument("--output", default="outputs/eval_report.json", help="Path to save JSON report.")
    args = parser.parse_args()

    cfg = load_config(args.config)
    data_cfg = cfg["data"]
    model_cfg = cfg["model"]

    from unsloth import FastLanguageModel

    print(f"[INFO] Loading model for evaluation: {args.model}")
    model, tokenizer = FastLanguageModel.from_pretrained(
        model_name=args.model,
        max_seq_length=model_cfg["max_seq_length"],
        load_in_4bit=model_cfg["load_in_4bit"],
    )
    FastLanguageModel.for_inference(model)

    report: Dict[str, Any] = {"model": args.model, "splits": {}}

    for label, path in [("en", data_cfg["eval_en_output"]), ("id", data_cfg["eval_id_output"])]:
        if not os.path.exists(path):
            print(f"[WARN] Split '{label}' not found at {path}, skipping.")
            continue
        rows = load_jsonl(path)
        if args.max_samples > 0:
            rows = rows[: args.max_samples]
        print(f"[INFO] Evaluating split '{label}' ({len(rows)} samples)...")
        metrics = evaluate_split(model, tokenizer, rows, args.max_new_tokens)
        report["splits"][label] = metrics
        print(
            f"  [{label.upper()}] STRICT  JSON={metrics['json_validity_pct']}% | "
            f"Tool={metrics['tool_accuracy_pct']}% | ExactArg={metrics['exact_arg_match_pct']}% | "
            f"Latency={metrics['avg_latency_sec']}s"
        )
        print(
            f"  [{label.upper()}] LENIENT JSON={metrics['lenient_json_pct']}% | "
            f"Tool={metrics['lenient_tool_pct']}% | ExactArg={metrics['lenient_arg_pct']}%"
        )

    os.makedirs(os.path.dirname(args.output), exist_ok=True)
    with open(args.output, "w", encoding="utf-8") as f:
        json.dump(report, f, indent=2, ensure_ascii=False)
    print(f"[DONE] Saved evaluation report -> {args.output}")


if __name__ == "__main__":
    main()
