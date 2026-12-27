# References & Technical Notes (`ai-tool-calling`)

Curated papers, official docs, datasets, and engineering lessons learned from building and benchmarking this bilingual (EN + ID) tool-calling SLM pipeline on a free Colab T4 GPU.

---

## 1. Foundational Papers

### Group Relative Policy Optimization (GRPO)
- **Paper:** *DeepSeekMath: Pushing the Limits of Mathematical Reasoning in Open Language Models* (DeepSeek-AI, Feb 2024)
- **Link:** https://arxiv.org/abs/2402.03300
- **Why it matters here:** GRPO removes the separate critic/value network required by PPO, replacing it with group-normalized rewards over multiple sampled outputs per prompt. That makes RL alignment feasible on a single 16 GB GPU (like Colab T4) using deterministic Python reward functions instead of training a separate reward model.

---

## 2. Official Documentation & Tooling

- **Unsloth — Reinforcement Learning & GRPO Tool Calling Docs:** https://docs.unsloth.ai/
  - Covers memory-efficient 4-bit QLoRA + GRPO training, custom Python reward functions, and GGUF export for local inference (`ollama`, `llama.cpp`).
- **Qwen2.5 Official Blog / Tool-Calling Format (Hermes-compatible):** https://qwen.ai/
  - Explains how Qwen2.5 adopted Hermes-style `<tools>`, `<tool_call>`, and `<tool_response>` XML blocks so it plugs cleanly into ecosystem parsers (such as vLLM's `--tool-call-parser hermes`).
- **Hugging Face Dataset — `NousResearch/hermes-function-calling-v1`:** https://huggingface.co/datasets/NousResearch/hermes-function-calling-v1
  - The primary real-world English tool-calling dataset used in `src/prepare_data.py` (`func_calling_singleturn` split).
- **Additional Public Function-Calling Datasets (for future scaling):**
  - `glaiveai/glaive-function-calling-v2` (~113k multi-turn conversations)
  - `Salesforce/xlam-function-calling-60k` (~60k diverse API tool schemas; gated license)

---

## 3. Engineering Discussion & Lessons Learned (From Our Runs)

### A. Why Cold-Start GRPO Failed & Why SFT Warmup Fixed It
In our initial cold-start GRPO smoke test on `Qwen2.5-1.5B-Instruct`, all 4 rollouts per prompt missed the strict `<think>...</think><tool_call>...</tool_call>` tag contract, producing `reward = -0.7` and `frac_reward_zero_std = 1.0` (zero gradient signal).

Running a **fast 1-epoch SFT warmup** (`src/train_sft.py`) on 810 bilingual examples (`EN=800, ID=10`) dropped training loss from `1.473 → 0.586` in ~5 minutes on T4 and raised **strict JSON validity** from:
- **EN:** `0.0% → 96.0%` (Tool accuracy: `90.0%`, Exact arg match: `68.0%`, avg latency `2.229s → 1.620s`)
- **ID:** `0.0% → 80.0%` (Tool accuracy: `60.0%`, Exact arg match: `10.0%` — e.g. `"makan siang nasi padang"` vs label `"nasi padang"`)

### B. Qwen2.5 Special Token Trap (`<tool_call>` / `</tool_call>`)
In Qwen2.5's tokenizer, `<tool_call>` and `</tool_call>` are stored as **special tokens** (`added_tokens_decoder`).
- Calling `tokenizer.decode(..., skip_special_tokens=True)` silently strips `<tool_call>` and `</tool_call>`, causing both evaluation and GRPO reward functions to falsely penalize valid tool calls as `0.0%` / `missing_tool_call_tag`.
- **Fix applied:**
  - `src/eval.py` decodes with `skip_special_tokens=False` and removes only chat control tokens (`<|im_end|>`, `<|endoftext|>`, `<|im_start|>`).
  - `src/train_grpo.py` wraps every reward function to decode `completion_ids` with `skip_special_tokens=False` before scoring.

### C. Strict vs Lenient Evaluation Metrics
When benchmarking a base model against a fine-tuned model:
- **Strict metrics** require `<tool_call>...</tool_call>` XML tags + Pydantic-valid JSON (what production automation backends expect).
- **Lenient metrics** (`parse_tool_call_lenient` in `src/rewards.py`) extract the first valid `ToolCallSchema` JSON object even without XML tags — giving an honest baseline comparison of the base model's raw tool-calling ability rather than showing `0.0%` solely due to formatting mismatch.

### D. Local Offline Deployment (GGUF + Ollama)
The 1.5B SFT adapter merged cleanly to 16-bit and exported to `Q4_K_M` GGUF via Unsloth:
- Artifact: `outputs/ai-tool-calling-gguf_gguf/Qwen2.5-1.5B-Instruct.Q4_K_M.gguf`
- Serve locally via `ollama create ai-tool-calling -f Modelfile` and run `python -m src.demo_cli --model ai-tool-calling`.

---

## 4. Further Reading Ideas
- Multi-turn RL with simulated tool-error feedback (self-healing retries)
- Structured constrained decoding (Outlines / XGrammar / llama.cpp GBNF grammars)
- Execution-based benchmarks (SQLite/DuckDB verification for Text-to-SQL agents)
