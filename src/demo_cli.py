"""Interactive local demo CLI powered by Ollama (100% offline).

Demonstrates TinyAgent-GRPO turning casual EN/ID user messages into strict
validated JSON tool calls and executing mock local tools.
"""

import argparse
import json
import time
from typing import Any, Dict

import requests

from src.rewards import parse_tool_call

DEMO_TOOLS = [
    {
        "name": "add_expense",
        "description": "Record a personal expense",
        "parameters": {
            "type": "object",
            "properties": {
                "item": {"type": "string"},
                "amount": {"type": "integer"},
                "category": {"type": "string", "enum": ["food", "transport", "shopping", "bills", "other"]},
            },
            "required": ["item", "amount", "category"],
        },
    },
    {
        "name": "create_reminder",
        "description": "Create a timed reminder",
        "parameters": {
            "type": "object",
            "properties": {
                "title": {"type": "string"},
                "time": {"type": "string"},
            },
            "required": ["title", "time"],
        },
    },
    {
        "name": "get_order",
        "description": "Check order status by order ID",
        "parameters": {
            "type": "object",
            "properties": {"order_id": {"type": "string"}},
            "required": ["order_id"],
        },
    },
    {
        "name": "create_ticket",
        "description": "Create a support or bug ticket",
        "parameters": {
            "type": "object",
            "properties": {
                "title": {"type": "string"},
                "priority": {"type": "string", "enum": ["low", "medium", "high", "critical"]},
            },
            "required": ["title", "priority"],
        },
    },
]

SYSTEM_PROMPT = f"""You are a reliable function-calling AI assistant.
Always reason briefly inside <think>...</think> tags, then output exactly one valid JSON tool call inside <tool_call>...</tool_call> tags.

<tools>
{json.dumps(DEMO_TOOLS, ensure_ascii=False)}
</tools>"""


def execute_mock_tool(name: str, arguments: Dict[str, Any]) -> str:
    if name == "add_expense":
        return f"[OK] Saved expense: {arguments.get('item')} = Rp{arguments.get('amount')} ({arguments.get('category')})"
    if name == "create_reminder":
        return f"[OK] Reminder scheduled: '{arguments.get('title')}' @ {arguments.get('time')}"
    if name == "get_order":
        return f"[OK] Order {arguments.get('order_id')}: IN_TRANSIT (est. arrival tomorrow)"
    if name == "create_ticket":
        return f"[OK] Ticket created [{str(arguments.get('priority', 'medium')).upper()}]: {arguments.get('title')}"
    return f"[WARN] Unknown mock tool '{name}' with args={arguments}"


def call_ollama(url: str, model: str, user_text: str) -> str:
    payload = {
        "model": model,
        "stream": False,
        "messages": [
            {"role": "system", "content": SYSTEM_PROMPT},
            {"role": "user", "content": user_text},
        ],
        "options": {"temperature": 0.0},
    }
    resp = requests.post(f"{url.rstrip('/')}/api/chat", json=payload, timeout=60)
    resp.raise_for_status()
    return resp.json()["message"]["content"]


def main() -> None:
    parser = argparse.ArgumentParser(description="ai-tool-calling offline Ollama demo CLI.")
    parser.add_argument("--model", default="ai-tool-calling", help="Ollama model name.")
    parser.add_argument("--ollama-url", default="http://localhost:11434", help="Ollama server URL.")
    args = parser.parse_args()

    print(f"ai-tool-calling Demo CLI (model={args.model}, url={args.ollama_url})")
    print("Type a message in English or Indonesian (or 'exit' to quit).\n")

    while True:
        try:
            user_text = input("You > ").strip()
        except (EOFError, KeyboardInterrupt):
            print("\nBye!")
            break
        if not user_text or user_text.lower() in ("exit", "quit"):
            break

        t0 = time.perf_counter()
        try:
            raw = call_ollama(args.ollama_url, args.model, user_text)
        except requests.RequestException as exc:
            print(f"[ERROR] Could not reach Ollama: {exc}\n")
            continue
        dt = time.perf_counter() - t0

        print(f"\nModel ({dt:.2f}s):\n{raw}")
        parsed, err = parse_tool_call(raw)
        if parsed is None:
            print(f"[VALIDATION FAILED] {err}\n")
        else:
            result = execute_mock_tool(parsed.name, parsed.arguments)
            print(f"{result}\n")


if __name__ == "__main__":
    main()
