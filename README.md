# ai-tool-calling

> A lightweight **1.5B–3B bilingual (EN + ID) tool-calling agent** aligned with **GRPO (Group Relative Policy Optimization)** using **Unsloth + TRL** and exported to **GGUF (`Q4_K_M`)** for 100% offline inference via **Ollama**.

Built to replace fragile prompt-engineered API calls in automation pipelines (n8n, Telegram bots, FastAPI backends) with a fast, private, schema-validated local model.

---

## Why This Project Matters

- **GRPO with Deterministic Python Rewards** — No separate reward model needed. Uses Pydantic schema validation, tag format checks, exact tool-name matching, and normalized argument scoring.
- **Real Public Dataset + Bilingual Eval** — Trained on real single-turn tool-calling examples from [`NousResearch/hermes-function-calling-v1`](https://huggingface.co/datasets/NousResearch/hermes-function-calling-v1) mixed with curated casual **Indonesian (`id`)** prompts mapped to English tool schemas.
- **Colab T4 Ready** — Configured for 4-bit QLoRA via Unsloth so the full pipeline runs on a free Google Colab T4 GPU (16 GB VRAM).
- **Offline Edge Deployment** — Exports directly to `Q4_K_M` GGUF and ships with a ready-to-use `Modelfile` + interactive CLI demo.

---

## Project Structure

```text
.
├── configs/
│   └── config.yaml          # Model, dataset, GRPO, and export settings
├── data/
│   └── id_eval_seed.jsonl   # Curated casual Indonesian tool-calling seed (EN schemas)
├── src/
│   ├── prepare_data.py      # Pulls HF dataset + builds bilingual train/eval JSONL splits
│   ├── rewards.py           # Deterministic GRPO reward functions (Pydantic-validated)
│   ├── train_grpo.py        # Unsloth + TRL GRPOTrainer script (T4 4-bit QLoRA)
│   ├── eval.py              # Base vs GRPO evaluation harness (EN & ID breakdown)
│   ├── export_gguf.py       # Export fine-tuned adapter to GGUF (Q4_K_M)
│   └── demo_cli.py          # Interactive offline Ollama demo executing mock tools
├── Modelfile                # Ollama model definition
├── requirements.txt
└── README.md
```

---

## Quickstart (Google Colab CLI / T4 GPU)

### 1. Install Dependencies
```bash
git clone https://github.com/andikaprasetyaaa/ai-tool-calling.git && cd ai-tool-calling
pip install -r requirements.txt
```

### 2. Prepare Bilingual Dataset (EN + ID)
```bash
python -m src.prepare_data --config configs/config.yaml
```
Generates:
- `data/train.jsonl` (English HF subset + Indonesian seed train split)
- `data/eval_en.jsonl` (held-out English benchmark)
- `data/eval_id.jsonl` (held-out Indonesian casual benchmark)

### 3. Benchmark the Base Model (Baseline)
```bash
python -m src.eval \
  --model unsloth/Qwen2.5-1.5B-Instruct-bnb-4bit \
  --max-samples 50 \
  --output outputs/eval_base.json
```

### 4. Run GRPO Fine-Tuning
```bash
python -m src.train_grpo --config configs/config.yaml
```
*(Tip: run `--max-steps 20` first for a quick smoke test before a full 200-step run.)*

### 5. Benchmark the GRPO-Tuned Model
```bash
python -m src.eval \
  --model outputs/ai-tool-calling \
  --max-samples 50 \
  --output outputs/eval_grpo.json
```

### 6. Export to GGUF & Run Offline with Ollama
```bash
python -m src.export_gguf --config configs/config.yaml
ollama create ai-tool-calling -f Modelfile
python -m src.demo_cli --model ai-tool-calling
```

---

## Reward Design (`src/rewards.py`)

| Reward Function | Range | What It Enforces |
|---|---|---|
| `format_reward` | `0.0` to `1.0` | Clean `<think>...</think>` and single `<tool_call>...</tool_call>` block |
| `json_schema_reward` | `-0.5` to `1.0` | Valid JSON conforming strictly to Pydantic `ToolCallSchema` |
| `tool_name_reward` | `-0.5` to `1.0` | Exact tool name match; penalizes hallucinated tool names |
| `arguments_reward` | `0.0` to `1.5` | Expected argument keys present + normalized value match |

---

## Benchmark Results *(fill after your Colab run)*

| Model | Split | Format Rate | JSON Validity | Tool Accuracy | Exact Arg Match | Avg Latency |
|---|---|---|---|---|---|---|
| Base `Qwen2.5-1.5B-Instruct` | EN | _TBD_ | _TBD_ | _TBD_ | _TBD_ | _TBD_ |
| Base `Qwen2.5-1.5B-Instruct` | ID | _TBD_ | _TBD_ | _TBD_ | _TBD_ | _TBD_ |
| **ai-tool-calling (GRPO)** | EN | _TBD_ | _TBD_ | _TBD_ | _TBD_ | _TBD_ |
| **ai-tool-calling (GRPO)** | ID | _TBD_ | _TBD_ | _TBD_ | _TBD_ | _TBD_ |

---

## Roadmap
- [ ] Add multi-turn self-healing loop (feed simulated tool errors back to the agent)
- [ ] Add FastAPI + n8n webhook wrapper example
- [ ] Publish final GGUF weights & eval charts to Hugging Face Hub
