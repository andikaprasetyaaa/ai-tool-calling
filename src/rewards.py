"""Deterministic Python reward functions for TinyAgent-GRPO.

Each reward function follows the TRL GRPOTrainer signature:
    func(prompts=..., completions=..., **kwargs) -> List[float]

Reward breakdown (max total = 4.5):
1. format_reward      (0.0 to 1.0): <think>...</think> and <tool_call>...</tool_call> present cleanly.
2. json_schema_reward (-0.5 to 1.0): Valid JSON matching strict Pydantic ToolCall schema.
3. tool_name_reward   (-0.5 to 1.0): Exact match against expected tool name & allowed tool list.
4. arguments_reward   (0.0 to 1.5): Required keys present + value match against ground truth.
"""

import json
import re
from typing import Any, Dict, List, Optional, Tuple

from pydantic import BaseModel, Field, ValidationError

THINK_RE = re.compile(r"<think>.*?</think>", re.DOTALL)
TOOL_CALL_RE = re.compile(r"<tool_call>\s*(\{.*?\})\s*</tool_call>", re.DOTALL)


class ToolCallSchema(BaseModel):
    name: str = Field(..., min_length=1)
    arguments: Dict[str, Any]


def _extract_text(completion: Any) -> str:
    """Handle both raw string completions and chat-message list completions."""
    if isinstance(completion, str):
        return completion
    if isinstance(completion, list) and completion:
        last = completion[-1]
        if isinstance(last, dict):
            return str(last.get("content", ""))
        return str(last)
    return str(completion)


def parse_tool_call(text: str) -> Tuple[Optional[ToolCallSchema], Optional[str]]:
    """Extract and validate strict <tool_call>{...}</tool_call> using Pydantic."""
    match = TOOL_CALL_RE.search(text)
    if not match:
        return None, "missing_tool_call_tag"
    raw_json = match.group(1).strip()
    try:
        obj = json.loads(raw_json)
    except json.JSONDecodeError:
        return None, "invalid_json"
    try:
        parsed = ToolCallSchema.model_validate(obj)
        return parsed, None
    except ValidationError:
        return None, "schema_mismatch"


def parse_tool_call_lenient(text: str) -> Tuple[Optional[ToolCallSchema], Optional[str]]:
    """Extract and validate the first valid ToolCallSchema JSON even without <tool_call> tags."""
    strict_parsed, _ = parse_tool_call(text)
    if strict_parsed is not None:
        return strict_parsed, None

    decoder = json.JSONDecoder()
    idx = 0
    found_json = False
    while idx < len(text):
        brace = text.find("{", idx)
        if brace == -1:
            break
        try:
            obj, end = decoder.raw_decode(text, brace)
            found_json = True
            if isinstance(obj, dict) and "name" in obj and "arguments" in obj:
                try:
                    return ToolCallSchema.model_validate(obj), None
                except ValidationError:
                    pass
            idx = end
        except json.JSONDecodeError:
            idx = brace + 1

    return None, "schema_mismatch" if found_json else "no_json_found"


def _normalize_value(val: Any) -> Any:
    if isinstance(val, str):
        return val.strip().lower()
    if isinstance(val, bool):
        return val
    if isinstance(val, (int, float)):
        return float(val)
    return val


def format_reward(completions: List[Any], **kwargs) -> List[float]:
    """Reward proper <think>...</think><tool_call>...</tool_call> formatting."""
    rewards: List[float] = []
    for comp in completions:
        text = _extract_text(comp)
        score = 0.0
        has_think = bool(THINK_RE.search(text))
        calls = TOOL_CALL_RE.findall(text)
        if has_think:
            score += 0.4
        if len(calls) == 1:
            score += 0.6
        elif len(calls) > 1:
            score += 0.1  # penalize multiple noisy calls
        rewards.append(score)
    return rewards


def json_schema_reward(completions: List[Any], **kwargs) -> List[float]:
    """Reward valid JSON that strictly conforms to ToolCallSchema."""
    rewards: List[float] = []
    for comp in completions:
        text = _extract_text(comp)
        parsed, err = parse_tool_call(text)
        if parsed is not None:
            rewards.append(1.0)
        elif err == "schema_mismatch":
            rewards.append(0.1)
        elif err == "invalid_json":
            rewards.append(-0.3)
        else:
            rewards.append(-0.5)
    return rewards


def tool_name_reward(
    completions: List[Any],
    expected: List[Dict[str, Any]],
    tools: Optional[List[List[Dict[str, Any]]]] = None,
    **kwargs,
) -> List[float]:
    """Reward selecting the exact expected tool name (penalize hallucinated names)."""
    rewards: List[float] = []
    for idx, comp in enumerate(completions):
        text = _extract_text(comp)
        parsed, _ = parse_tool_call(text)
        if parsed is None:
            rewards.append(-0.2)
            continue

        exp_name = expected[idx].get("name")
        allowed_names = set()
        if tools is not None and idx < len(tools):
            for t in tools[idx]:
                if isinstance(t, dict) and "name" in t:
                    allowed_names.add(t["name"])

        if parsed.name == exp_name:
            rewards.append(1.0)
        elif allowed_names and parsed.name not in allowed_names:
            rewards.append(-0.5)  # hallucinated tool
        else:
            rewards.append(0.0)
    return rewards


def arguments_reward(
    completions: List[Any],
    expected: List[Dict[str, Any]],
    **kwargs,
) -> List[float]:
    """Reward matching expected argument keys and values."""
    rewards: List[float] = []
    for idx, comp in enumerate(completions):
        text = _extract_text(comp)
        parsed, _ = parse_tool_call(text)
        if parsed is None:
            rewards.append(0.0)
            continue

        exp_args = expected[idx].get("arguments", {}) or {}
        pred_args = parsed.arguments or {}

        if not exp_args:
            rewards.append(1.5 if not pred_args else 0.75)
            continue

        matched_keys = 0
        matched_vals = 0
        for key, exp_val in exp_args.items():
            if key in pred_args:
                matched_keys += 1
                pred_val = pred_args[key]
                n_exp = _normalize_value(exp_val)
                n_pred = _normalize_value(pred_val)
                if n_exp == n_pred:
                    matched_vals += 1
                elif isinstance(n_exp, str) and isinstance(n_pred, str) and (n_exp in n_pred or n_pred in n_exp):
                    matched_vals += 0.6

        key_score = 0.5 * (matched_keys / len(exp_args))
        val_score = 1.0 * (matched_vals / len(exp_args))
        rewards.append(round(key_score + val_score, 4))
    return rewards


ALL_REWARD_FUNCS = [
    format_reward,
    json_schema_reward,
    tool_name_reward,
    arguments_reward,
]
