<div align="center">

# ai-tool-calling

**Turn messy English & Indonesian chat into strict, Pydantic-validated JSON tool calls — 100% offline with zero API cost.**

[![Python](https://img.shields.io/badge/Python-3.9%2B-3776AB?logo=python&logoColor=white)](https://www.python.org/)
[![Unsloth](https://img.shields.io/badge/Trained%20with-Unsloth-16A34A)](https://docs.unsloth.ai/)
[![TRL](https://img.shields.io/badge/RL-GRPO%20%28TRL%29-7C3AED)](https://huggingface.co/docs/trl/index)
[![Qwen2.5](https://img.shields.io/badge/Base%20Model-Qwen2.5%201.5B%20%2F%207B-2563EB)](https://qwen.ai/)
[![Ollama](https://img.shields.io/badge/Deploy-Ollama%20GGUF%20Q4__K__M-0F172A)](https://ollama.com/)
[![MCP](https://img.shields.io/badge/Claude-Local%20MCP%20Server-D97706)](https://modelcontextprotocol.io/)

<br/>

![ai-tool-calling offline terminal demo](assets/demo.gif)

*Real-world bilingual demo running completely offline on Ollama (`localhost:11434`).*

</div>

---

## What Does This Project Actually Do?

Automation workflows (**n8n, Telegram bots, FastAPI backends, accounting tools, Claude agents**) break when a small LLM chats casually instead of emitting clean JSON, invents tool names, or drops quotes.

This repository trains a **small open-weight model (`Qwen2.5-1.5B` on free Colab T4, or `Qwen2.5-7B` on A100)** to reliably convert natural **English & casual Indonesian** messages into strict executable JSON tool calls:

```text
Input  : "makan siang nasi padang 32rb"
Output : <think>Select `add_expense` with the required arguments...</think>
         <tool_call>
         {"name": "add_expense", "arguments": {"item": "makan siang nasi padang", "amount": 32000, "category": "food"}}
         </tool_call>
```

---

## End-to-End Architecture

![End-to-End Architecture Diagram](assets/architecture.png)

### Hybrid Agent Flow (with Claude Code / Claude Desktop)

```mermaid
flowchart LR
    U["User Prompt (EN / ID)"] --> C["Claude (Frontier Orchestrator)"]
    C -->|"Hard coding / reasoning"| C
    C -->|"Fast repetitive chat-to-JSON"| M["Local MCP Server (src/mcp_server.py)"]
    M --> O["Ollama Offline (ai-tool-calling GGUF)"]
    O --> P["Pydantic Validation (strict / lenient)"]
    P -->|"Clean JSON Tool Call ($0 API cost)"| C
```

---

## Prompt Engineering vs SFT vs GRPO — Differences & Trade-offs

| Approach | Setup Effort | Token Cost per Request | Format Reliability (Small SLM) | Trade-offs / Consequences |
|---|---|---|---|---|
| **Prompt Engineering (Few-Shot)** | ~5 min (no GPU) | **High** — repeat rules & examples on every call | Low on 1.5B (`0%` strict XML in our base eval) | Fast to prototype, but slower, pricier, and brittle for strict parsers |
| **SFT (Supervised Fine-Tuning)** | ~5–10 min on T4 | **Low** — rules live inside model weights | **Very High** (`96.0%` EN / `80.0%` ID strict JSON) | Needs clean labeled examples; mild skew if one language is underrepresented |
| **GRPO (RL Alignment)** | ~15–25 min after SFT | **Low** — same compact prompt | Refines accuracy via deterministic Python rewards | **Consequence:** needs SFT warmup first (otherwise cold-start `zero_std = 1.0`) and careful KL `beta` so it doesn't drift off-format |
| **GGUF (`Q4_K_M`) + Ollama** | ~5 min export | **$0** offline runtime | Preserves tool-calling format locally | Slight quantization trade-off vs FP16, huge win in VRAM/RAM & speed (~1 GB for 1.5B, ~4.5 GB for 7B) |

---

## Verified Benchmark Results

![Benchmark Chart: Qwen2.5-7B Base vs SFT (63,909 rows)](assets/benchmark_chart.png)

### Run 2 — `Qwen2.5-7B-Instruct` on **63,909 rows** (NVIDIA L4, `glaive-function-calling-v2` + ID)
Trained for 1 epoch (`4,687` packed steps, `3h 54m`, **loss `1.428 → 0.0566`**) on `62,909` EN + `1,000` balanced ID examples (`40` unique × `25`). Evaluated on **100 held-out EN** and **20 held-out casual ID** prompts.

| Model | Split | Strict JSON | Strict Tool | Strict Arg | Lenient JSON | Lenient Tool | Lenient Arg | Avg Latency |
|---|---|---|---|---|---|---|---|---|
| Base `Qwen2.5-7B-Instruct` | EN | `46.0%` | `46.0%` | `21.0%` | `97.0%` | `97.0%` | `54.0%` | `1.561s` |
| Base `Qwen2.5-7B-Instruct` | ID | `35.0%` | `35.0%` | `25.0%` | `100.0%` | `100.0%` | `50.0%` | `1.898s` |
| **`ai-tool-calling-7B` (SFT, 63.9k)** | **EN** | **`100.0%`** | **`100.0%`** | **`68.0%`** | **`100.0%`** | **`100.0%`** | **`68.0%`** | **`1.586s`** |
| **`ai-tool-calling-7B` (SFT, 63.9k)** | **ID** | **`100.0%`** | **`100.0%`** | **`65.0%`** | **`100.0%`** | **`100.0%`** | **`65.0%`** | **`1.525s`** |

> **Highlights:**
> - **100.0% Strict JSON & 100.0% Strict Tool Accuracy** on **both** English (`n=100`) and casual Indonesian (`n=20`)!
> - **Strict Exact Argument Match** jumped **+47.0%** on EN (`21.0% → 68.0%`) and **+40.0%** on ID (`25.0% → 65.0%`).
> - **Indonesian Latency** dropped **19.7%** (`1.898s → 1.525s`).

### Run 1 — `Qwen2.5-1.5B-Instruct` on **810 rows** (Free Colab T4, `hermes-function-calling-v1`)
Evaluated on 50 held-out EN and 10 held-out ID prompts (`5 min` training).

| Model | Split | Strict JSON | Strict Tool | Strict Arg | Lenient JSON | Lenient Tool | Lenient Arg | Avg Latency |
|---|---|---|---|---|---|---|---|---|
| Base `Qwen2.5-1.5B-Instruct` | EN | `0.0%` | `0.0%` | `0.0%` | `70.0%` | `62.0%` | `46.0%` | `2.204s` |
| Base `Qwen2.5-1.5B-Instruct` | ID | `0.0%` | `0.0%` | `0.0%` | `100.0%` | `90.0%` | `20.0%` | `1.019s` |
| **`ai-tool-calling-1.5B` (SFT, 810)** | **EN** | **`96.0%`** | **`90.0%`** | **`68.0%`** | **`96.0%`** | **`90.0%`** | **`68.0%`** | **`1.584s`** |
| **`ai-tool-calling-1.5B` (SFT, 810)** | **ID** | **`80.0%`** | **`60.0%`** | **`10.0%`** | **`80.0%`** | **`60.0%`** | **`10.0%`** | **`1.076s`** |

- **Strict** = requires exact `<tool_call>...</tool_call>` XML wrapper + Pydantic-valid JSON (what strict automation parsers require).
- **Lenient** = extracts the first Pydantic-valid `ToolCallSchema` JSON anywhere in the output (fair baseline for raw tool-calling ability).

### Before vs After (Real Output on Indonesian Input)

**Prompt:** `"makan siang nasi padang 32rb"`

<table>
<tr>
<th>Before (Base Model — Fails Strict Parser)</th>
<th>After (<code>ai-tool-calling</code> SFT — Passes 100%)</th>
</tr>
<tr>
<td>

```text
think
I need to record an expense. The add_expense tool
seems appropriate for this task...

{"name": "add_expense", "arguments": {"item": "nasi padang", "amount": 32000, ...}}
```
Missing `<tool_call>` XML wrapper → automation crashes.

</td>
<td>

```xml
<think>
Select `add_expense` with the required arguments extracted from the user request.
</think>
<tool_call>
{"name": "add_expense", "arguments": {"item": "makan siang nasi padang", "amount": 32000, "category": "food"}}
</tool_call>
```
Valid XML + Pydantic JSON → executes immediately.

</td>
</tr>
</table>

---

## How GRPO Rewards Work (`src/rewards.py`)

No separate critic/reward model is needed. Every rollout is scored deterministically in pure Python (max **4.5 points**):

| Reward Function | Range | What It Enforces |
|---|---|---|
| `format_reward` | `0.0` to `+1.0` | Clean `<think>...</think>` and exactly one `<tool_call>...</tool_call>` block |
| `json_schema_reward` | `-0.5` to `+1.0` | Valid JSON passing strict **Pydantic `ToolCallSchema`** |
| `tool_name_reward` | `-0.5` to `+1.0` | Exact tool name match; penalizes hallucinated tool names |
| `arguments_reward` | `0.0` to `+1.5` | Expected argument keys present + normalized value match |

### Key Engineering Lessons Learned
1. **Cold-start GRPO needs SFT warmup:** Starting GRPO directly on `Qwen2.5-1.5B-Instruct` caused all rollouts to miss `<tool_call>` (`reward = -0.7`, `frac_reward_zero_std = 1.0`, zero gradient). A 5-minute SFT warmup solved this immediately.
2. **Qwen2.5 `<tool_call>` special token trap:** In Qwen2.5's tokenizer, `<tool_call>` and `</tool_call>` are registered as special tokens. Decoding with `skip_special_tokens=True` silently strips them. Both `src/eval.py` and `src/train_grpo.py` now force `skip_special_tokens=False` before scoring.
3. **Always report Strict + Lenient together:** Showing only Strict made the base model look like `0.0%` everywhere, hiding that it already emits valid raw JSON (`70%` EN / `100%` ID). Reporting both tells the honest engineering story.
4. **Language balance matters:** v1 had `800` EN vs `10` ID train rows, which caused mild ID skew. v2 expands [`data/id_eval_seed.jsonl`](data/id_eval_seed.jsonl) to **60 unique casual Indonesian prompts** (with upsampling in config).

---

## Project Structure

```text
.
├── assets/
│   ├── demo.gif             # Animated offline terminal demo
│   ├── architecture.png     # End-to-end visual pipeline diagram
│   └── benchmark_chart.png  # Base vs SFT benchmark chart
├── configs/
│   ├── config.yaml          # Default T4 (16GB) preset — Qwen2.5-1.5B
│   └── config_a100.yaml     # A100/L4 preset — Qwen2.5-7B, LoRA r=32, GRPO G=8
├── data/
│   └── id_eval_seed.jsonl   # 60 curated casual Indonesian tool-calling prompts
├── docs/
│   └── references.md        # Curated papers, docs, datasets, and deep notes
├── src/
│   ├── prepare_data.py      # Pulls HF Hermes dataset + builds balanced EN/ID splits
│   ├── rewards.py           # Deterministic GRPO rewards + strict/lenient Pydantic parsers
│   ├── train_sft.py         # Fast SFT warmup (Unsloth 4-bit QLoRA)
│   ├── train_grpo.py        # Merges SFT adapter + runs TRL GRPOTrainer
│   ├── eval.py              # Strict + Lenient EN/ID benchmark harness
│   ├── export_gguf.py       # Export to GGUF (Q4_K_M) for Ollama / llama.cpp
│   ├── demo_cli.py          # Interactive offline Ollama demo executing mock tools
│   └── mcp_server.py        # Local FastMCP server for Claude Code / Claude Desktop
├── Modelfile                # Ollama model definition
└── requirements.txt
```

---

## Quickstart

### A. Free Google Colab (T4 GPU — `Qwen2.5-1.5B`)
```bash
git clone https://github.com/andikaprasetyaaa/ai-tool-calling.git && cd ai-tool-calling
pip install -r requirements.txt

python -m src.prepare_data --config configs/config.yaml
python -m src.train_sft --config configs/config.yaml --epochs 2.0
python -m src.train_grpo --config configs/config.yaml --model outputs/ai-tool-calling-sft
python -m src.eval --model unsloth/Qwen2.5-1.5B-Instruct-bnb-4bit --max-samples 50 --output outputs/eval_base.json
python -m src.eval --model outputs/ai-tool-calling-sft --max-samples 50 --output outputs/eval_sft.json
python -m src.eval --model outputs/ai-tool-calling --max-samples 50 --output outputs/eval_grpo.json
python -m src.export_gguf --config configs/config.yaml --adapter-dir outputs/ai-tool-calling
```

### B. Colab Pro / A100 / L4 (`Qwen2.5-7B`, LoRA `r=32`, GRPO `G=8`)
Swap `--config configs/config.yaml` with `--config configs/config_a100.yaml`!

### C. Run 100% Offline with Ollama
```powershell
ollama create ai-tool-calling -f Modelfile
python -m src.demo_cli --model ai-tool-calling
```

### D. Use as a Local MCP Server (Claude Code Hybrid Agent)
```powershell
pip install mcp
claude mcp add local-tool-caller -- python -m src.mcp_server
```
*(Configure via `OLLAMA_URL` and `OLLAMA_MODEL` env vars; defaults to `http://localhost:11434` and `ai-tool-calling`.)*

---

## Related Papers, Datasets & Documentation

| Category | Resource | Link |
|---|---|---|
| **Paper (GRPO)** | *DeepSeekMath: Pushing the Limits of Mathematical Reasoning in Open Language Models* (arXiv:2402.03300) | [Read Paper](https://arxiv.org/abs/2402.03300) |
| **RL / QLoRA** | Unsloth — GRPO & Tool Calling Documentation | [docs.unsloth.ai](https://docs.unsloth.ai/) |
| **Trainer** | Hugging Face TRL — `GRPOTrainer` & `SFTTrainer` Docs | [TRL Docs](https://huggingface.co/docs/trl/index) |
| **Model** | Qwen2.5 Tool Calling & Hermes Format Overview | [qwen.ai](https://qwen.ai/) |
| **Dataset (EN)** | `NousResearch/hermes-function-calling-v1` | [Hugging Face](https://huggingface.co/datasets/NousResearch/hermes-function-calling-v1) |
| **Dataset (Scale)** | `glaiveai/glaive-function-calling-v2` (~113k rows) | [Hugging Face](https://huggingface.co/datasets/glaiveai/glaive-function-calling-v2) |
| **Dataset (APIs)** | `Salesforce/xlam-function-calling-60k` (~60k rows) | [Hugging Face](https://huggingface.co/datasets/Salesforce/xlam-function-calling-60k) |
| **Local Inference** | Ollama & `llama.cpp` GGUF Quantization | [ollama.com](https://ollama.com/) |
| **Agent Protocol** | Model Context Protocol (MCP) | [modelcontextprotocol.io](https://modelcontextprotocol.io/) |
| **Deep Notes** | Engineering lessons learned from our Colab T4 runs | [docs/references.md](docs/references.md) |

---

## Roadmap
- [x] Bilingual EN + ID dataset loader (`hermes` + `glaive-function-calling-v2` 113k) & 60-prompt ID benchmark
- [x] **100.0% Strict JSON & Tool Accuracy** on `Qwen2.5-7B` (63,909 rows, EN + ID)
- [x] SFT warmup + merged GRPO RL pipeline (T4 1.5B & A100/L4 7B presets)
- [x] Strict + Lenient Pydantic evaluation harness
- [x] GGUF `Q4_K_M` export + offline Ollama CLI demo
- [x] Local FastMCP server for Claude Code hybrid workflows
- [ ] Run GRPO polish stage on top of the 7B 63.9k SFT checkpoint
- [ ] Add FastAPI + n8n webhook wrapper example
- [ ] Publish final GGUF weights to Hugging Face Hub
