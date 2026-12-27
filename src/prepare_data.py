"""Prepare bilingual (EN + ID) tool-calling datasets for GRPO training & evaluation.

Sources:
- English: NousResearch/hermes-function-calling-v1 (Hugging Face)
- Indonesian: data/id_eval_seed.jsonl (curated casual ID prompts -> English tool schemas)
"""

import argparse
import ast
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
GLAIVE_USER_RE = re.compile(r"USER:\s*(.*?)\s*ASSISTANT:", re.DOTALL)
GLAIVE_FC_RE = re.compile(r"<functioncall>\s*(\{.*?\})\s*(?:<\|endoftext\|>|FUNCTION RESPONSE:|USER:|ASSISTANT:|$)", re.DOTALL)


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


def _safe_parse_obj(raw: str) -> Any:
    """Parse JSON first, falling back to Python literal (handles single-quoted dicts)."""
    try:
        return json.loads(raw)
    except json.JSONDecodeError:
        try:
            return ast.literal_eval(raw)
        except (ValueError, SyntaxError):
            return None


def parse_hermes_tools(system_content: str) -> Optional[List[Dict[str, Any]]]:
    match = TOOLS_BLOCK_RE.search(system_content)
    if not match:
        return None
    raw = match.group(1).strip()
    parsed = _safe_parse_obj(raw)
    if isinstance(parsed, list):
        return [normalize_tool_schema(t) for t in parsed if isinstance(t, dict)]
    if isinstance(parsed, dict):
        return [normalize_tool_schema(parsed)]

    # Hermes sometimes stores one JSON/dict object per line inside <tools>...</tools>
    tools = []
    for line in raw.splitlines():
        line = line.strip().rstrip(",")
        if not line:
            continue
        obj = _safe_parse_obj(line)
        if isinstance(obj, dict):
            tools.append(normalize_tool_schema(obj))
    return tools if tools else None


def normalize_tool_schema(tool: Dict[str, Any]) -> Dict[str, Any]:
    if "type" in tool and tool.get("type") == "function" and isinstance(tool.get("function"), dict):
        return tool["function"]
    return tool


def parse_tools_field(raw_tools: Any) -> Optional[List[Dict[str, Any]]]:
    """Parse tools from a top-level Hugging Face column (string, list, or dict)."""
    if not raw_tools:
        return None
    if isinstance(raw_tools, str):
        parsed = _safe_parse_obj(raw_tools.strip())
    else:
        parsed = raw_tools
    if isinstance(parsed, list):
        tools = [normalize_tool_schema(t) for t in parsed if isinstance(t, dict)]
        return tools if tools else None
    if isinstance(parsed, dict):
        return [normalize_tool_schema(parsed)]
    return None


def parse_hermes_row(
    row: Dict[str, Any], idx: int, stats: Optional[Dict[str, int]] = None
) -> Optional[Dict[str, Any]]:
    def _skip(reason: str) -> None:
        if stats is not None:
            stats[reason] = stats.get(reason, 0) + 1

    conversations = row.get("conversations") or []
    if not conversations:
        _skip("no_conversations")
        return None

    system_msg = ""
    user_msg = ""
    expected_call = None

    for msg in conversations:
        role = msg.get("from") or msg.get("role") or ""
        value = msg.get("value") or msg.get("content") or ""
        if role == "system":
            system_msg = value
        elif role in ("human", "user") and not user_msg:
            user_msg = value.strip()
        elif role in ("gpt", "assistant") and expected_call is None:
            m = TOOL_CALL_RE.search(value)
            raw_call = m.group(1).strip() if m else value.strip()
            call_obj = _safe_parse_obj(raw_call)
            if isinstance(call_obj, dict) and "name" in call_obj:
                args_obj = call_obj.get("arguments", {})
                if isinstance(args_obj, str):
                    args_obj = _safe_parse_obj(args_obj) or {}
                expected_call = {
                    "name": call_obj["name"],
                    "arguments": args_obj if isinstance(args_obj, dict) else {},
                }
            elif m:
                _skip("bad_tool_call_json")
                return None

    if not user_msg:
        _skip("no_user_msg")
        return None
    if expected_call is None:
        _skip("no_tool_call")
        return None

    tools = parse_tools_field(row.get("tools")) or parse_hermes_tools(system_msg)
    if not tools:
        _skip("no_tools")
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


def _extract_json_objects(text: str) -> List[Dict[str, Any]]:
    """Extract all top-level JSON objects from a raw string using raw_decode."""
    decoder = json.JSONDecoder()
    objs: List[Dict[str, Any]] = []
    idx = 0
    while idx < len(text):
        brace = text.find("{", idx)
        if brace == -1:
            break
        try:
            obj, end = decoder.raw_decode(text, brace)
            if isinstance(obj, dict):
                objs.append(obj)
            idx = end
        except json.JSONDecodeError:
            idx = brace + 1
    return objs


def parse_glaive_row(
    row: Dict[str, Any], idx: int, stats: Optional[Dict[str, int]] = None
) -> Optional[Dict[str, Any]]:
    """Parse one row from glaiveai/glaive-function-calling-v2 into our standard schema."""
    def _skip(reason: str) -> None:
        if stats is not None:
            stats[reason] = stats.get(reason, 0) + 1

    system_text = str(row.get("system") or "")
    chat_text = str(row.get("chat") or "")
    if not system_text or not chat_text:
        _skip("missing_fields")
        return None
    if "<functioncall>" not in chat_text:
        _skip("no_functioncall")
        return None

    tools_raw = _extract_json_objects(system_text)
    tools = [normalize_tool_schema(t) for t in tools_raw if "name" in t]
    if not tools:
        _skip("no_tools")
        return None

    u_match = GLAIVE_USER_RE.search(chat_text)
    if not u_match:
        _skip("no_user_msg")
        return None
    user_msg = u_match.group(1).strip()
    if not user_msg:
        _skip("empty_user_msg")
        return None

    fc_match = GLAIVE_FC_RE.search(chat_text)
    if not fc_match:
        _skip("no_fc_match")
        return None

    raw_fc = fc_match.group(1).strip()
    call_obj = _safe_parse_obj(raw_fc)
    if not isinstance(call_obj, dict) or "name" not in call_obj:
        # Handle Glaive's common single-quoted arguments string: {"name": "x", "arguments": '{"a": 1}'}
        fixed = raw_fc.replace("'{", "{").replace("}'", "}")
        call_obj = _safe_parse_obj(fixed)
    if not isinstance(call_obj, dict) or "name" not in call_obj:
        _skip("bad_fc_json")
        return None

    args_obj = call_obj.get("arguments", {})
    if isinstance(args_obj, str):
        args_obj = _safe_parse_obj(args_obj) or {}
    if not isinstance(args_obj, dict):
        args_obj = {}

    expected_call = {"name": str(call_obj["name"]), "arguments": args_obj}
    return {
        "id": f"en_{idx}",
        "language": "en",
        "tools": tools,
        "user": user_msg,
        "expected": expected_call,
        "prompt": build_prompt_messages(tools, user_msg),
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Prepare bilingual EN+ID GRPO dataset.")
    parser.add_argument("--config", default="configs/config.yaml", help="Path to config YAML.")
    args = parser.parse_args()

    cfg = load_config(args.config)
    data_cfg = cfg["data"]
    rng = random.Random(data_cfg["seed"])

    hf_dataset = data_cfg["hf_dataset"]
    hf_subset = data_cfg.get("hf_subset")
    print(f"[INFO] Loading Hugging Face dataset: {hf_dataset} (subset={hf_subset})")
    if hf_subset:
        raw_ds = load_dataset(hf_dataset, hf_subset, split="train")
    else:
        raw_ds = load_dataset(hf_dataset, split="train")

    is_glaive = "glaive" in hf_dataset.lower()
    en_records = []
    skip_stats: Dict[str, int] = {}
    for idx, row in enumerate(raw_ds):
        parsed = (
            parse_glaive_row(row, idx, stats=skip_stats)
            if is_glaive
            else parse_hermes_row(row, idx, stats=skip_stats)
        )
        if parsed is not None:
            en_records.append(parsed)

    print(f"[INFO] Parsed {len(en_records)} valid single-turn EN tool-calling records. Skip stats: {skip_stats}")
    if not en_records and len(raw_ds) > 0:
        print(f"[WARN] 0 EN rows parsed! Sample row keys={list(raw_ds[0].keys())}")
        sample_conv = raw_ds[0].get("conversations", [])[:3]
        print(f"[WARN] Sample conversations preview={str(sample_conv)[:1000]}")
        print(f"[WARN] Sample gpt msg={str([m for m in raw_ds[0].get('conversations', []) if m.get('from') in ('gpt', 'assistant')][:1])[:500]}")
    rng.shuffle(en_records)

    n_eval = min(data_cfg["max_en_eval"], len(en_records) // 5)
    n_train = min(data_cfg["max_en_train"], len(en_records) - n_eval)

    en_eval = en_records[:n_eval]
    en_train = en_records[n_eval : n_eval + n_train]

    id_rows = load_id_seed(data_cfg["id_seed_path"])
    id_train, id_eval = split_id_dataset(id_rows, data_cfg["id_train_ratio"], data_cfg["seed"])

    id_upsample = int(data_cfg.get("id_upsample", 1))
    id_train_balanced = id_train * max(id_upsample, 1)

    train_all = en_train + id_train_balanced
    rng.shuffle(train_all)

    save_jsonl(data_cfg["train_output"], train_all)
    save_jsonl(data_cfg["eval_en_output"], en_eval)
    save_jsonl(data_cfg["eval_id_output"], id_eval)

    print(
        f"[DONE] Saved {len(train_all)} train rows -> {data_cfg['train_output']} "
        f"(EN={len(en_train)}, ID={len(id_train_balanced)} [{len(id_train)} unique x{id_upsample}])"
    )
    print(f"[DONE] Saved {len(en_eval)} EN eval rows -> {data_cfg['eval_en_output']}")
    print(f"[DONE] Saved {len(id_eval)} ID eval rows -> {data_cfg['eval_id_output']}")


if __name__ == "__main__":
    main()
