# AI from First Principles

Rebuilding modern artificial intelligence from its mathematical foundations: linear algebra,
calculus and probability, then neural networks, Transformers, and the training, inference and
research of language models.

The aim is to **derive it, implement it, train it, measure it, and then extend it**. Each topic
is written up as a technical note with derivations, a from-scratch implementation,
reproducible experiments, exercises and revision questions.


**Website:** https://siddharthpaul2005.github.io/Intelligent_systems-dev/

## Curriculum

| # | Area |
|---|---|
| 00 | [Mathematical foundations](00-mathematical-foundations/README.md) |
| 01 | [Classical machine learning](01-classical-machine-learning/README.md) |
| 02 | [Neural networks](02-neural-networks/README.md) |
| 03 | [Deep learning](03-deep-learning/README.md) |
| 04 | [Natural language processing](04-natural-language-processing/README.md) |
| 05 | [Attention](05-attention/README.md) |
| 06 | [Transformers](06-transformers/README.md) |
| 07 | [Language models](07-language-models/README.md) |
| 08 | [LLM engineering](08-llm-engineering/README.md) |
| 09 | [Advanced architectures](09-advanced-architectures/README.md) |
| 10 | [Training infrastructure](10-training-infrastructure/README.md) |
| 11 | [AI research](11-ai-research/README.md) |

- Plan: [roadmap](curriculum/roadmap.md)
- Status of every topic: [progress](curriculum/progress.yaml)
- Session history: [log](LOG.md)

## Method

Every topic goes through the same steps: historical context → intuition → mathematics (full
derivations) → architecture and complexity → from-scratch implementation → experiments →
supplementary university material and papers.

A topic's status moves `NOT_STARTED → LEARNING → IMPLEMENTED → EXPERIMENTED → DOCUMENTED →
MASTERED`, and only when there is evidence for it in this repository.

## Hardware

AMD Ryzen 5000H, 16 GB RAM, NVIDIA RTX 3050 Laptop (4 GB VRAM). Experiments are sized for this
machine. Larger runs go to cloud GPUs, and each one notes that it did.

## Running locally

```powershell
uv sync
uv run python scripts/build_site.py
uv run mkdocs serve
```
