# Roadmap

The goal is to rebuild modern AI from first principles: derive it, implement it, train it,
measure it, and eventually extend it. Each phase builds on the ones before it. Progress is
tracked in `progress.yaml`, and statuses move only when there is evidence.

| Phase | Area | Capstone build (evidence) |
|---|---|---|
| 0 | Mathematical foundations | `linalg/` and `autodiff` toy modules; derivation notebook |
| 1 | Classical ML | Linear/logistic regression, SVM, trees, k-means, PCA from scratch in NumPy |
| 2 | Neural networks | Scalar autograd engine → NumPy NN library with training on MNIST |
| 3 | Deep learning | CNN on CIFAR-10, char-level LSTM, VAE; GPU training pipeline |
| 4 | NLP | Word2Vec from scratch; seq2seq with attention for a small translation task |
| 5 | Attention | Attention / multi-head attention modules, tested against PyTorch |
| 6 | Transformers | Full encoder-decoder Transformer; reproduce a small result from the paper |
| 7 | Language models | Byte-level BPE tokenizer; GPT trained from scratch locally; CS336 assignments |
| 8 | LLM engineering | SFT + LoRA/QLoRA on a ~1B model; DPO; quantised inference with a KV cache |
| 9 | Advanced architectures | Modern block (RoPE/GQA/RMSNorm/SwiGLU), MoE layer, tiny Mamba, tiny diffusion model |
| 10 | Systems | Triton/CUDA kernels (fused softmax, matmul, FlashAttention-style); DDP/FSDP on cloud |
| 11 | Research | Reproduce 2–3 papers; one original research project written up properly |

## Engineering track (runs in parallel)

| Track | When it starts | Capstone build |
|---|---|---|
| Systems programming (C/C++, architecture, OS, concurrency) | During phases 0–2 | Cache-aware matmul in C++ with SIMD + OpenMP, checked against the roofline model |
| PyTorch internals | After the NumPy autograd engine | Custom autograd Functions, a profiled AMP training loop, a custom C++ op |
| GPU programming | After phase 6 | SGEMM kernel tuned step by step; Triton fused attention |
| Distributed systems | Phases 8–10 | Ring all-reduce built from scratch; DDP/FSDP and tensor parallelism on cloud GPUs; a mini vLLM-style server |

## Rough pacing (15–20 h/week)

- Phases 0–2: about 4–6 months. The mathematics underlies everything else.
- Phases 3–6: about 5–6 months.
- Phases 7–8: about 4–6 months. CS336 is the milestone here.
- Phases 9–11: continuous and overlapping, and they lead into the M.Tech.

Pacing adapts: move faster through what is already known, and slow down when evidence is thin.
