# Offline LLM Evaluation Harness & Functional Prompt Taxonomy

> **100% offline, reproducible prompt-engineering benchmarking infrastructure and empirical taxonomy**
> Built for the Integrated M.Tech AI & ML Master's Thesis: *"A Functional Taxonomy of Prompt Engineering for Large Language Models"* (VIT Bhopal University, March 2026)

---

## Overview

Prompt engineering techniques are commonly grouped by surface syntax rather than causal mechanism. This project formalizes a **5-category functional taxonomy** across **20 prompting methods** and evaluates all methods under fixed decoding controls (`T = 0.0`, `top_p = 1.0`, `max_tokens = 2048`) on local **Phi-3-mini-4k-instruct (`3.8B`, FP16)** running offline on an **NVIDIA RTX 3050 (`4.29 GB` VRAM, CUDA `12.1`)** across **72 controlled experiments**.

### Five Functional Categories
1. **Cognitive Structuring** — Explicit intermediate reasoning traces (`Chain-of-Thought`, `Tree-of-Thought`, `Graph-of-Thought`, `Zero-Shot CoT`, `Few-Shot CoT`)
2. **Verification** — Post-generation redundancy and factual checks (`Self-Consistency`, `Verify`, `Fact-Checking`, `Consensus Voting`, `Cross-Validation`)
3. **External Grounding** — Pre-generation evidence retrieval (`RAG`, `Agentic RAG`, `Tool-Augmented`, `Knowledge-Base`, `Search-Grounded`)
4. **Optimization** — Automated prompt/embedding search (`P-tuning`, `GAAPO`, `AutoPrompt`)
5. **Structural Conditioning** — Input/output constraint enforcement (`Format Templates`, `Control Structures`)

---

## Experimental Setup & Offline Benchmarks

- **Local Inference Stack:** `Phi-3-mini-4k-instruct` (`7.6 GB` FP16 safetensors) loaded strictly from local weights (`~3s` load, `0` external API calls)
- **GSM8K:** `7,473` train / `1,319` test multi-step math reasoning problems
- **MMLU:** `15,908` multiple-choice questions across `57` subject domains
- **Hallucination Suite:** Local `HaluEval` (`4.2 MB` arrow) + `TruthfulQA` (`1.8 MB` arrow)
- **Taxonomy Classifier:** TF-IDF mechanism vectorization + Logistic Regression (3-fold CV) achieving `1.00` precision, recall, and F1 across all 20 methods (`p < 0.001`)

---

## Key Empirical Results (Table 4.1 & 4.2 Summary)

| Category | Representative Method | Accuracy Gain vs. Zero-Shot | Error Reduction | Token Efficiency |
| :--- | :--- | :---: | :---: | :---: |
| **External Grounding** | Agentic RAG | **+32.1%** | **-72%** | `0.55x` |
| **External Grounding** | RAG | **+30.3%** | **-68%** | `0.68x` |
| **Cognitive Structuring** | Tree-of-Thought | **+28.5%** | **-51%** | `0.42x` |
| **Cognitive Structuring** | Chain-of-Thought | **+23.6%** | **-42%** | `0.56x` |
| **Verification** | Verify | **+19.8%** | **-58%** | `0.45x` |
| **Verification** | Self-Consistency | **+15.2%** | **-65%** | `0.38x` |
| **Optimization** | GAAPO | **+14.8%** | **-32%** | **`2.4x`** |
| **Optimization** | P-tuning | **+12.4%** | **-28%** | **`2.2x`** |
| **Structural Conditioning** | Control Structures | **+9.2%** | **-21%** | `0.95x` |

**Statistical Validation:** Bonferroni-corrected Welch's *t*-tests confirmed large effect sizes over baseline (`d = 2.31` External Grounding, `d = 1.82` Cognitive Structuring, `d = 1.54` Verification; all `p < 0.001`). Deep reasoning methods increased accuracy strongly at ~`1.8x` token cost and `+40%` latency, whereas prompt optimization delivered `+11–15%` gains at `2.1x–2.4x` token efficiency.

---

## Repository Contents

- [`docs/21MIM10005_Allen_Fletcher_Master_Thesis.pdf`](docs/21MIM10005_Allen_Fletcher_Master_Thesis.pdf) — Full 63-page thesis report, statistical appendices, and verification receipts.
