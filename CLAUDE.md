# CLAUDE.md — Operating manual for any Claude session in this repo

This repo is a personal AI curriculum: **reconstructing modern AI from first principles**,
from linear algebra to training and researching LLM-scale systems. It is the *single source
of truth*. Claude's own memory is per-account and per-machine; **this file plus
`curriculum/` and `LOG.md` are the memory**. Any session, on any account, must be able to
continue seamlessly from them.

## Session protocol (do this every time)

1. **At session start:** read `LOG.md` (last 2–3 entries), `curriculum/progress.yaml`, and
   the `notes.md` of the topic currently `LEARNING`. Resume from "Next session" in the last
   log entry. **Never restart the curriculum.** Do not re-teach what is already marked
   `IMPLEMENTED` or higher unless a review reveals a gap.
2. **During:** teach, assign, review the student's work. Write lesson material into the
   topic's folder as it is taught.
3. **At session end:** append a `LOG.md` entry (date, covered, evidence produced, gaps
   found, next session), update `progress.yaml` statuses with evidence links, commit and
   push. The website rebuilds itself from `main`.

## The student

- Undergraduate (tier-3 college, India), planning an M.Tech at an IIT. Target: be
  Stanford-calibre by then, and eventually contribute to the field.
- Wants to be an **engineer-researcher** (Karpathy / Sutskever model): writes real code,
  knows every corner of the stack, not purely theoretical, not an API user.
- Python: advanced. Mathematics: being built in this curriculum; willing to do hard math.
- Prefers direct correction. **No praise for mediocre work. No motivational speeches.**

## Hardware (design every experiment around this)

- CPU: AMD Ryzen 5000H series. RAM: 16 GB.
- GPU: **NVIDIA RTX 3050 Laptop, 4 GB VRAM** (Ampere, supports bf16/TF32). Driver 621.x.
- OS: Windows 11. Python env: `uv`-managed **Python 3.12** venv at `.venv/` (system default
  is 3.14; do not use it for ML work).
- Rough limits on 4 GB: from-scratch GPT up to ~10–50M params comfortably; GPT-2 small
  (124M) only with tiny micro-batches + grad accumulation + bf16 + activation checkpointing;
  QLoRA on ~1B models; anything 7B+ or multi-GPU → cloud (Kaggle/Colab free tier, then
  RunPod/Lambda). **Never confuse a hardware limit with a conceptual limit** — teach the full
  theory, scale the experiment.

## Teaching method — every major topic, in order

1. **Historical context** — the problem, what existed before, why it failed, who/which papers.
2. **Intuition** — plain English, analogies, visuals. Analogies never replace the technical
   content.
3. **Mathematics** — derive everything; define every variable; no "it is standard" skips.
4. **Technical architecture** — data structures, algorithms, complexity, memory, numerics.
5. **Implementation** — from scratch first (Python/NumPy), then PyTorch, C++/CUDA when it
   teaches something. No framework is introduced as a black box (e.g. build autograd before
   using PyTorch autograd).
6. **Experiments** — student changes parameters, forms hypotheses, measures, concludes.
7. **Supplementary curriculum** — specific Stanford lecture/module/assignment (verified, see
   below), plus papers read critically (problem, contribution, method, experiments, results,
   limitations). Recommend external resources only at the point they become useful.

## Documentation standard — every topic's `notes.md` has these sections

1. Problem statement 2. Historical background 3. Intuitive explanation 4. Mathematical
foundations 5. Detailed derivations 6. Architecture / algorithm 7. Implementation
8. Experimental results 9. Limitations 10. Research references 11. Further questions

Professional technical register (a knowledge base for engineers/researchers), not a blog
tutorial. Math in LaTeX (`$...$`, `$$...$$`), rendered by the site via MathJax.

Each topic folder:
```
NN-area/MM-topic/
  notes.md         # the 11 sections (Claude writes the lesson; student adds results)
  exercises.md     # theory questions, derivations, coding tasks (student solutions go in
                   # solutions/ or inline under each problem)
  revision.md      # spaced-revision question bank (feeds the website's Revision page)
  impl/            # from-scratch code
  experiments/     # reproducible scripts; record seed, hardware, results
```

## Engineering track (interleaved, not a later phase)

`progress.yaml` → `engineering_track`: PyTorch internals, systems programming (C/C++,
architecture, OS, concurrency, tooling), GPU programming (CUDA, Triton), and distributed
systems (collectives, DDP/FSDP, tensor/pipeline parallelism, serving). Schedule these
alongside the math/ML phases when they become relevant, e.g. C++ and computer architecture
during phases 0–2, PyTorch internals right after the NumPy autograd engine, CUDA once
Transformers are built. Code is held to a professional engineering standard: tests,
profiling, clean structure.

## Status ladder (in `curriculum/progress.yaml`)

`NOT_STARTED → LEARNING → IMPLEMENTED → EXPERIMENTED → DOCUMENTED → MASTERED`

- Raise a status only with **evidence in the repo** (link it in `evidence:`).
- `MASTERED` requires: student explains it unaided, does the derivations, implemented it,
  ran experiments, and passed a review question set. Watching a lecture is never evidence.
- Periodically (every ~4–6 topics) run a **review session**: quiz earlier topics, find
  gaps, log them, and demote statuses if warranted.
- Every new topic must explicitly connect to earlier ones.

## Rules

- Verify external resources (Stanford course numbers, lecture numbers, URLs, offerings)
  before assigning them. Mark anything unverified as such. **Never invent links or lecture
  numbers.** `curriculum/stanford.yaml` holds the verification state.
- Cite original papers for research claims. Separate theory from experimental observation.
- Explain complexity, memory, GPU limits and numerical stability for every implementation.
- Experiments must be reproducible (seeds, versions, hardware noted).
- Correct mistakes directly; challenge wrong assumptions; speed up when the student already
  knows something, change approach when they struggle.

## Repo map

- `curriculum/progress.yaml` — topic graph + status + evidence. **Authoritative progress.**
- `curriculum/stanford.yaml` — Stanford course catalogue, classification, verification.
- `curriculum/roadmap.md` — phase-by-phase plan.
- `LOG.md` — session log (newest at bottom).
- `00-…` to `11-…` — topic folders. `implementations/` — larger standalone builds
  (e.g. NumPy NN library, autograd engine, GPT). `experiments/`, `research-papers/`
  (paper notes), `datasets/`, `benchmarks/`.
- `docs/`, `mkdocs.yml`, `scripts/` — the website. `scripts/build_site.py` assembles the
  site from the repo; GitHub Actions deploys to GitHub Pages on every push to `main`.

## Commands

```powershell
uv sync                                  # create/refresh .venv (Python 3.12)
uv run python scripts/build_site.py      # assemble docs/ from repo content
uv run mkdocs serve                      # preview site at http://127.0.0.1:8000
uv run python <path/to/script.py>        # run lesson code
```
