"""Assemble the website's docs/ folder from the repository.

The repo is the single source of truth; docs/ is a generated build artefact (git-ignored).

    uv run python scripts/build_site.py && uv run mkdocs serve

Layout produced:
    docs/index.md                  <- README.md + current status
    docs/dashboard/                <- progress, revision bank, Stanford checklist, roadmap, log
    docs/learn/NN-area/...         <- topic folders (notes.md becomes the section index)
    docs/library/...               <- implementations, experiments, papers, datasets, benchmarks
"""

from __future__ import annotations

import re
import shutil
from pathlib import Path

import yaml

ROOT = Path(__file__).resolve().parent.parent
DOCS = ROOT / "docs"
ASSETS = Path(__file__).resolve().parent / "site_assets"

PHASE_DIRS = sorted(p for p in ROOT.iterdir() if p.is_dir() and re.match(r"^\d\d-", p.name))
LIBRARY_DIRS = ["implementations", "experiments", "research-papers", "datasets", "benchmarks"]
CODE_SUFFIXES = {".py": "python", ".cu": "cuda", ".cpp": "cpp", ".c": "c", ".h": "cpp"}
IMAGE_SUFFIXES = {".png", ".jpg", ".jpeg", ".svg", ".gif", ".webp"}
SKIP_DIRS = {"__pycache__", ".venv", ".git", "raw", "data", "outputs"}

STATUS_ORDER = ["NOT_STARTED", "LEARNING", "IMPLEMENTED", "EXPERIMENTED", "DOCUMENTED", "MASTERED"]
STATUS_BADGE = {
    "NOT_STARTED": "⬜ Not started",
    "LEARNING": "🟦 Learning",
    "IMPLEMENTED": "🟨 Implemented",
    "EXPERIMENTED": "🟧 Experimented",
    "DOCUMENTED": "🟩 Documented",
    "MASTERED": "⭐ Mastered",
}


def fix_links(text: str) -> str:
    """notes.md is published as index.md; keep relative links working."""
    text = re.sub(r"(\]\([^)\s]*?)notes\.md", r"\1index.md", text)
    # Source files are rendered on the topic's generated code.md page.
    text = re.sub(r"\]\((?:impl|experiments)/[^)\s]+\.(?:py|cu|cpp|c|h)\)", "](code.md)", text)
    return pad_display_math(text)


def pad_display_math(text: str) -> str:
    """Arithmatex only treats $$...$$ as display math when it is its own Markdown block.
    Notes are written GitHub-style ($$ directly under a line of prose), so insert blank
    lines around every block whose delimiters are lines consisting of just `$$`."""
    out: list[str] = []
    in_math = in_code = False
    for line in text.split("\n"):
        s = line.strip()
        if s.startswith("```"):
            in_code = not in_code
        if not in_code and s == "$$":
            if not in_math and out and out[-1].strip():
                out.append("")
            out.append(line)
            if in_math:
                out.append("")
            in_math = not in_math
            continue
        out.append(line)
    return "\n".join(out)


def copy_tree_markdown(src: Path, dst: Path) -> None:
    """Copy every .md under src into dst, renaming notes.md -> index.md, and generate a
    code.md page per folder that contains source files (in impl/ or experiments/)."""
    for path in src.rglob("*"):
        rel = path.relative_to(src)
        if path.suffix.lower() in IMAGE_SUFFIXES and not any(p in {".venv", ".git"} for p in rel.parts):
            (dst / rel).parent.mkdir(parents=True, exist_ok=True)   # plots in outputs/ are wanted
            shutil.copy(path, dst / rel)
            continue
        if any(part in SKIP_DIRS for part in rel.parts):
            continue
        if path.suffix == ".md":
            out = dst / rel
            if path.name == "notes.md":
                out = out.with_name("index.md")
            out.parent.mkdir(parents=True, exist_ok=True)
            out.write_text(fix_links(path.read_text(encoding="utf-8")), encoding="utf-8")

    # Code pages: one per folder that has impl/ or experiments/ source files.
    for folder in [src, *[p for p in src.rglob("*") if p.is_dir()]]:
        if any(part in SKIP_DIRS for part in folder.relative_to(src).parts):
            continue
        files = []
        for sub in ("impl", "experiments"):
            d = folder / sub
            if d.is_dir():
                files += sorted(f for f in d.rglob("*") if f.suffix in CODE_SUFFIXES
                                and not any(p in SKIP_DIRS for p in f.parts))
        if not files:
            continue
        lines = ["# Code", "", "Source files for this topic, rendered for offline reading.", ""]
        for f in files:
            lang = CODE_SUFFIXES[f.suffix]
            lines += [f"## `{f.relative_to(folder).as_posix()}`", "", f"```{lang}",
                      f.read_text(encoding="utf-8").rstrip(), "```", ""]
        out = dst / folder.relative_to(src) / "code.md"
        out.parent.mkdir(parents=True, exist_ok=True)
        out.write_text("\n".join(lines), encoding="utf-8")


def load_progress() -> dict:
    return yaml.safe_load((ROOT / "curriculum" / "progress.yaml").read_text(encoding="utf-8"))


def build_progress_page(progress: dict) -> str:
    groups = progress["phases"] + progress.get("engineering_track", [])
    all_topics = [t for ph in groups for t in ph["topics"]]
    counts = {s: sum(t["status"] == s for t in all_topics) for s in STATUS_ORDER}
    lines = [
        "# Progress",
        "",
        "Generated from `curriculum/progress.yaml`. A status moves only when there is evidence in the repo.",
        "",
        "| Status | Topics |",
        "|---|---|",
        *[f"| {STATUS_BADGE[s]} | {counts[s]} |" for s in STATUS_ORDER],
        f"| **Total** | **{len(all_topics)}** |",
        "",
    ]
    for ph in groups:
        if ph is progress.get("engineering_track", [None])[0]:
            lines += ["---", "", "# Engineering track", "",
                      "Studied alongside the phases, not after them.", ""]
        done = sum(STATUS_ORDER.index(t["status"]) >= 2 for t in ph["topics"])
        lines += [f"## {ph['title']}", "", f"{done}/{len(ph['topics'])} topics at Implemented or higher.", "",
                  "| Topic | Status | Evidence |", "|---|---|---|"]
        for t in ph["topics"]:
            title = t["title"]
            if t.get("path"):
                title = f"[{title}](../learn/{t['path']}/index.md)"
            ev = ", ".join(f"`{e}`" for e in t.get("evidence", [])) or "—"
            lines.append(f"| {title} | {STATUS_BADGE[t['status']]} | {ev} |")
        lines.append("")
    return "\n".join(lines)


def build_stanford_page() -> str:
    data = yaml.safe_load((ROOT / "curriculum" / "stanford.yaml").read_text(encoding="utf-8"))
    cats = ["core_prerequisite", "core_ai", "advanced_ai", "research_specialization", "optional_support"]
    names = {"core_prerequisite": "Core prerequisites", "core_ai": "Core AI", "advanced_ai": "Advanced AI",
             "research_specialization": "Research specialisations", "optional_support": "Optional supporting"}
    lines = ["# Stanford supplementary curriculum", "",
             "Generated from `curriculum/stanford.yaml`. **Unverified** means the course has not yet been "
             "checked against official Stanford sources. Nothing is assigned until it has been verified.", ""]
    for c in cats:
        rows = [x for x in data["courses"] if x["category"] == c]
        if not rows:
            continue
        lines += [f"## {names[c]}", "", "| Course | Title | Verified | Completion | Notes |", "|---|---|---|---|---|"]
        for x in rows:
            v = {True: "✅", "partial": "🟡 partial"}.get(x.get("verified"), "❔ unverified")
            lines.append(f"| **{x['code']}** | {x['title']} | {v} | {x.get('completion', '')} | {x.get('notes', '')} |")
        lines.append("")
    lines += ["## External resources (used at the point of need)", ""] + [f"- {e}" for e in data.get("external", [])]
    return "\n".join(lines)


def build_revision_page() -> str:
    lines = [
        "# Revision bank",
        "",
        "Every topic's `revision.md`, collected on one page. Answer each question out loud or on paper "
        "**before** you open it. Use **Random question** for spaced recall.",
        "",
        '<div class="rev-controls"><button class="md-button md-button--primary" id="rev-random">'
        'Random question</button> <button class="md-button" id="rev-collapse">Collapse all</button></div>',
        "",
    ]
    found = False
    for phase in PHASE_DIRS:
        for rev in sorted(phase.rglob("revision.md")):
            found = True
            topic_rel = rev.parent.relative_to(ROOT).as_posix()
            body = rev.read_text(encoding="utf-8")
            body = re.sub(r"^# .*\n", "", body, count=1)            # drop the file's H1
            body = re.sub(r"^(#+) ", lambda m: "#" + m.group(1) + " ", body, flags=re.M)  # demote
            lines += [f"## {rev.parent.name}", "", f"*Topic notes: [{topic_rel}](../learn/{topic_rel}/index.md)*", "",
                      body.strip(), ""]
    if not found:
        lines.append("No revision questions yet.")
    return "\n".join(lines)


def build_home(progress: dict) -> str:
    readme = (ROOT / "README.md").read_text(encoding="utf-8")
    cur = progress["meta"].get("current_topic")
    cur_t = next((t for ph in progress["phases"] for t in ph["topics"] if t["id"] == cur), None)
    banner = ""
    if cur_t:
        link = f"learn/{cur_t['path']}/index.md" if cur_t.get("path") else "dashboard/index.md"
        banner = (f'!!! info "Currently studying"\n    **[{cur_t["title"]}]({link})**: '
                  f'{STATUS_BADGE[cur_t["status"]]}\n\n')
    readme = re.sub(r"\]\((\d\d-[^)]+)\)", r"](learn/\1)", readme)
    readme = readme.replace("](curriculum/roadmap.md)", "](dashboard/roadmap.md)")
    readme = readme.replace("](curriculum/progress.yaml)", "](dashboard/index.md)")
    readme = readme.replace("](LOG.md)", "](dashboard/log.md)")
    return banner + readme


def main() -> None:
    if DOCS.exists():
        shutil.rmtree(DOCS)
    DOCS.mkdir()
    shutil.copytree(ASSETS, DOCS, dirs_exist_ok=True)

    progress = load_progress()
    (DOCS / "index.md").write_text(build_home(progress), encoding="utf-8")

    dash = DOCS / "dashboard"
    dash.mkdir()
    (dash / "index.md").write_text(build_progress_page(progress), encoding="utf-8")
    (dash / "revision.md").write_text(build_revision_page(), encoding="utf-8")
    (dash / "stanford.md").write_text(build_stanford_page(), encoding="utf-8")
    shutil.copy(ROOT / "curriculum" / "roadmap.md", dash / "roadmap.md")
    shutil.copy(ROOT / "LOG.md", dash / "log.md")

    for phase in PHASE_DIRS:
        copy_tree_markdown(phase, DOCS / "learn" / phase.name)
    (DOCS / "learn" / "index.md").write_text(
        "# Learn\n\nThe curriculum by phase. Each topic opens on its notes, with exercises, "
        "revision questions and code alongside.\n\n"
        + "\n".join(f"- [{p.name}]({p.name}/README.md)" for p in PHASE_DIRS), encoding="utf-8")

    for name in LIBRARY_DIRS:
        if (ROOT / name).is_dir():
            copy_tree_markdown(ROOT / name, DOCS / "library" / name)
    (DOCS / "library" / "index.md").write_text(
        "# Library\n\nStandalone implementations, experiments, paper notes, dataset cards, benchmarks.\n\n"
        + "\n".join(f"- [{n}]({n}/README.md)" for n in LIBRARY_DIRS), encoding="utf-8")

    print(f"docs/ built: {sum(1 for _ in DOCS.rglob('*.md'))} pages")


if __name__ == "__main__":
    main()
