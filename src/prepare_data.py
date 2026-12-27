"""Prepare bilingual (EN + ID) tool-calling datasets for GRPO training & evaluation.

Sources:
- English: NousResearch/hermes-function-calling-v1 (Hugging Face)
- Indonesian: data/id_eval_seed.jsonl (curated casual ID prompts -> English tool schemas)
"""

import argparse
import json
import os
import random
import re
from typing import Any, Dict, List, Optional, Tuple

import yaml
from datasets import load_dataset

SYSTEM_PROMPT = """You are a reliable function-calling AI assistant.
You will be given a list of available tools in JSON format.
Always reason briefly inside <think>...</think> tags, then output exactly one valid JSON tool call inside <tool_call>...</tool_call> tags.

Format:
<think>
brief reasoning about which tool and arguments to use
</think>
<tool_call>
{"name": "tool_name", "arguments": {"arg_name": "value"}}
</tool_call>"""

TOOL_CALL_RE = re.compile(r"<tool_call>\s*(\{.*?\})\s*</tool_call>", re.DOTALL)
TOOLS_BLOCK_RE = re.compile(r"<tools>\s*(.*?)\s*</tools>", re.DOTALL)


def load_config(path: str) -> Dict[str, Any]:
    with open(path, "r", encoding="utf-8") as f:
        return yaml.safe_load(f)


def build_prompt_messages(tools: List[Dict[str, Any]], user_message: str) -> List[Dict[str, str]]:
    tools_json = json.dumps(tools, ensure_ascii=False)
    system = f"{SYSTEM_PROMPT}\n\n<tools>\n{tools_json}\n</tools>"
    return [
        {"role": "system", "content": system},
        {"role": "user", "content": user_message},
    ]


def parse_hermes_tools(system_content: str) -> Optional[List[Dict[str, Any]]]:
    match = TOOLS_BLOCK_RE.search(system_content)
    if not match:
        return None
    raw = match.group(1).strip()
    try:
        parsed = json.loads(raw)
        if isinstance(parsed, list):
            return [normalize_tool_schema(t) for t in parsed if isinstance(t, dict)]
        if isinstance(parsed, dict):
            return [normalize_tool_schema(parsed)]
    except json.JSONDecodeError:
        # Hermes sometimes stores one JSON object per line inside <tools>...</tools>
        tools = []
        for line in raw.splitlines():
            line = line.strip()
            if not line:
                continue
            try:
                tools.append(normalize_tool_schema(json.loads(line)))
            except json.JSONDecodeError:
                return None
        return tools if tools else None
    return None


def normalize_tool_schema(tool: Dict[str, Any]) -> Dict[str, Any]:
    if "type" in tool and tool.get("type") == "function" and isinstance(tool.get("function"), dict):
        return tool["function"]
    return tool


def parse_hermes_row(row: Dict[str, Any], idx: int) -> Optional[Dict[str, Any]]:
    conversations = row.get("conversations") or []
    if not conversations:
        return None

    system_msg = ""
    user_msg = ""
    expected_call = None

    for msg in conversations:
        role = msg.get("from") or msg.get("role") or ""
        value = msg.get("value") or msg.get("content") or ""
        if role in ("system",):
            system_msg = value
        elif role in ("human", "user") and not user_msg:
            user_msg = value.strip()
        elif role in ("gpt", "assistant") and expected_call is None:
            m = TOOL_CALL_RE.search(value)
            if m:
                try:
                    call_obj = json.loads(m.group(1))
                    if isinstance(call_obj, dict) and "name" in call_obj and "arguments" in call_obj:
                        expected_call = {
                            "name": call_obj["name"],
                            "arguments": call_obj["arguments"] if isinstance(call_obj["arguments"], dict) else {},
                        }
                except json.JSONDecodeError:
                    return None

    if not system_msg or not user_msg or expected_call is None:
        return None

    tools = parse_hermes_tools(system_msg)
    if not tools:
        return None

    return {
        "id": f"en_{idx}",
        "language": "en",
        "tools": tools,
        "user": user_msg,
        "expected": expected_call,
        "prompt": build_prompt_messages(tools, user_msg),
    }


def load_id_seed(path: str) -> List[Dict[str, Any]]:
    items = []
    with open(path, "r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            obj = json.loads(line)
            obj["prompt"] = build_prompt_messages(obj["tools"], obj["user"])
            items.append(obj)
    return items


def save_jsonl(path: str, rows: List[Dict[str, Any]]) -> None:
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with open(path, "w", encoding="utf-8") as f:
        for row in rows:
            f.write(json.dumps(row, ensure_ascii=False) + "\n")


def split_id_dataset(
    id_rows: List[Dict[str, Any]], train_ratio: float, seed: int
) -> Tuple[List[Dict[str, Any]], List[Dict[str, Any]]]:
    rng = random.Random(seed)
    shuffled = list(id_rows)
    rng.shuffle(shuffled)
    split_idx = int(len(shuffled) * train_ratio)
    return shuffled[:split_idx], shuffled[split_idx:]


def main() -> None:
    parser = argparse.ArgumentParser(description="Prepare bilingual EN+ID GRPO dataset.")
    parser.add_argument("--config", default="configs/config.yaml", help="Path to config YAML.")
    args = parser.parse_args()

    cfg = load_config(args.config)
    data_cfg = cfg["data"]
    rng = random.Random(data_cfg["seed"])

    print(f"[INFO] Loading Hugging Face dataset: {data_cfg['hf_dataset']} ({data_cfg['hf_subset']})")
    raw_ds = load_dataset(data_cfg["hf_dataset"], data_cfg["hf_subset"], split="train")

    en_records = []
    for idx, row in enumerate(raw_ds):
        parsed = parse_hermes_row(row, idx)
        if parsed is not None:
            en_records.append(parsed)

    print(f"[INFO] Parsed {len(en_records)} valid single-turn EN tool-calling records.")
    rng.shuffle(en_records)

    n_eval = min(data_cfg["max_en_eval"], len(en_records) // 5)
    n_train = min(data_cfg["max_en_train"], len(en_records) - n_eval)

    en_eval = en_records[:n_eval]
    en_train = en_records[n_eval : n_eval + n_train]

    id_rows = load_id_seed(data_cfg["id_seed_path"])
    id_train, id_eval = split_id_dataset(id_rows, data_cfg["id_train_ratio"], data_cfg["seed"])

    train_all = en_train + id_train
    rng.shuffle(train_all)

    save_jsonl(data_cfg["train_output"], train_all)
    save_jsonl(data_cfg["eval_en_output"], en_eval)
    save_jsonl(data_cfg["eval_id_output"], id_eval)

    print(f"[DONE] Saved {len(train_all)} train rows -> {data_cfg['train_output']} (EN={len(en_train)}, ID={len(id_train)})")
    print(f"[DONE] Saved {len(en_eval)} EN eval rows -> {data_cfg['eval_en_output']}")
    print(f"[DONE] Saved {len(id_eval)} ID eval rows -> {data_cfg['eval_id_output']}")


if __name__ == "__main__":
    main()
