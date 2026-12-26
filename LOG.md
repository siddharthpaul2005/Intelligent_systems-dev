# Session Log

Newest entry at the bottom. Every session appends one entry. A new Claude session reads the
last 2–3 entries and resumes from **Next session**.

---

## 2026-12-26 — Session 1: Programme setup + Lesson 1 opened

**Covered**
- Agreed the programme: goals, teaching method, documentation standard, status ladder
  (see `CLAUDE.md`).
- Repo scaffolded; website (MkDocs Material → GitHub Pages) set up; Python 3.12 `uv`
  environment with PyTorch CUDA.
- Hardware confirmed: RTX 3050 Laptop with **4 GB** VRAM (not 8 GB).
- Syllabus changes: stochastic calculus moved to phase 9 (next to diffusion); added numerical
  linear algebra, matrix calculus, diffusion models, a tokenisation/data track.
- Lesson 1 written: `00-mathematical-foundations/01-vectors-and-matrices/`.

**Evidence produced**
- None by the student yet.

**Gaps / open items**
- `curriculum/stanford.yaml`: no course verified yet. Verify each course before assigning its
  lectures (CS229 / CS224N / CS336 / CS25 first).

**Next session**
- Student works through Lesson 1 `exercises.md` (Parts A–D) and runs the two experiments.
- Review the student's derivations and code. If solid, move `la-vectors-matrices` to
  IMPLEMENTED/EXPERIMENTED and start `la-matmul-transforms`.
