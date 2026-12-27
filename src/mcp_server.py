"""Local MCP Server exposing `ai-tool-calling` (Ollama) to Claude Code / Claude Desktop.

Lets a frontier orchestrator (Claude) offload fast, repetitive EN/ID chat-to-JSON
tool extraction to your offline fine-tuned 1.5B SLM at zero API cost.

Run:
    pip install mcp requests pydantic
    python -m src.mcp_server

Register in Claude Code:
    claude mcp add local-tool-caller -- python -m src.mcp_server
"""

import json
import os
from typing import Any, Dict, List

import requests
from mcp.server.fastmcp import FastMCP

from src.demo_cli import DEMO_TOOLS
from src.rewards import parse_tool_call, parse_tool_call_lenient

OLLAMA_URL = os.getenv("OLLAMA_URL", "http://localhost:11434").rstrip("/")
OLLAMA_MODEL = os.getenv("OLLAMA_MODEL", "ai-tool-calling")

mcp = FastMCP("ai-tool-calling")


def _build_system_prompt(tools: List[Dict[str, Any]]) -> str:
    return (
        "You are a reliable function-calling AI assistant.\n"
        "You will be given a list of available tools in JSON format.\n"
        "Always reason briefly inside <think>...</think> tags, then output exactly one "
        "valid JSON tool call inside <tool_call>...</tool_call> tags.\n\n"
        f"<tools>\n{json.dumps(tools, ensure_ascii=False)}\n</tools>"
    )


def _call_ollama(system_prompt: str, user_text: str) -> str:
    payload = {
        "model": OLLAMA_MODEL,
        "stream": False,
        "messages": [
            {"role": "system", "content": system_prompt},
            {"role": "user", "content": user_text},
        ],
        "options": {"temperature": 0.0},
    }
    resp = requests.post(f"{OLLAMA_URL}/api/chat", json=payload, timeout=60)
    resp.raise_for_status()
    return str(resp.json()["message"]["content"])


@mcp.tool()
def list_default_tools() -> List[Dict[str, Any]]:
    """Return the built-in default tool schemas supported out of the box."""
    return DEMO_TOOLS


@mcp.tool()
def extract_tool_call(text: str, tools_json: str = "") -> Dict[str, Any]:
    """Parse an English or Indonesian user message into a validated JSON tool call using local Ollama.

    Args:
        text: Raw user message (e.g., "makan siang nasi padang 32rb" or "check order ORD-8821").
        tools_json: Optional JSON array of custom tool schemas. Leave empty to use default tools.
    """
    if tools_json.strip():
        try:
            tools = json.loads(tools_json)
            if not isinstance(tools, list):
                return {"ok": False, "error": "tools_json must be a JSON array of tool definitions."}
        except json.JSONDecodeError as exc:
            return {"ok": False, "error": f"Invalid tools_json: {exc}"}
    else:
        tools = DEMO_TOOLS

    try:
        raw = _call_ollama(_build_system_prompt(tools), text)
    except requests.RequestException as exc:
        return {
            "ok": False,
            "error": f"Could not reach Ollama at {OLLAMA_URL} (model={OLLAMA_MODEL}): {exc}",
        }

    strict_parsed, strict_err = parse_tool_call(raw)
    if strict_parsed is not None:
        return {
            "ok": True,
            "mode": "strict",
            "model": OLLAMA_MODEL,
            "tool_call": strict_parsed.model_dump(),
            "raw_response": raw,
        }

    lenient_parsed, _ = parse_tool_call_lenient(raw)
    if lenient_parsed is not None:
        return {
            "ok": True,
            "mode": "lenient",
            "model": OLLAMA_MODEL,
            "tool_call": lenient_parsed.model_dump(),
            "raw_response": raw,
        }

    return {
        "ok": False,
        "mode": "failed",
        "model": OLLAMA_MODEL,
        "error": strict_err or "no_valid_tool_call",
        "raw_response": raw,
    }


if __name__ == "__main__":
    mcp.run()
