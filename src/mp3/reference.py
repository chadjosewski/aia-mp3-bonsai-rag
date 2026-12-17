"""Curate the book's Reference (v1.4: every panel, setting and operator) into sections for the PDF.

MP1's curation reads only the chapters. MP3 adds the Reference (D-PLAN.107). It is cut the same
way the chapters are: page furniture removed (the "tested on" box, screenshots, HTML comments),
links reduced to their text, the generated "Buttons and settings" snippets inlined where the page
includes them, and the page cut into one section per panel heading (##, ### or ####).

The snippets quote Bonsai's own source, so that text is GPL-3.0-or-later; the book's prose is
CC BY-SA 4.0. Both are named in the PDF's notice.
"""

from __future__ import annotations

import json
import re
from pathlib import Path

INCLUDE = re.compile(r'^(\s*)--8<--\s+"([^":]+):([^"]+)"\s*$')
SNIP_START = re.compile(r"^--8<--\s+\[start:([^\]]+)\]\s*$")
SNIP_END = re.compile(r"^--8<--\s+\[end:([^\]]+)\]\s*$")
IMAGE = re.compile(r"!\[[^\]]*\]\([^)]*\)(\{[^}]*\})?")
LINK = re.compile(r"\[([^\]]+)\]\([^)]*\)")
COMMENT = re.compile(r"<!--.*?-->", re.S)
TESTED_ON = re.compile(r'<div class="tested-on"[^>]*>.*?</div>', re.S)
FOLDED = re.compile(r'^\?\?\?\+?\s+\w+\s+"([^"]+)"\s*$')
HEADING = re.compile(r"^(#{1,4})\s+(.*?)\s*$")


def slug(text: str) -> str:
    return re.sub(r"[^a-z0-9]+", "-", text.lower()).strip("-")


def load_snippets(snippet_dir: Path) -> dict[tuple[str, str], str]:
    """Map (file, section) to the section's text, for every `--8<-- [start:x]` block."""
    out = {}
    for path in sorted(Path(snippet_dir).rglob("*.md")):
        rel = path.relative_to(snippet_dir.parent).as_posix()  # e.g. reference/project-overview.md
        name, buf = None, []
        for line in path.read_text(encoding="utf-8").splitlines():
            m = SNIP_START.match(line)
            if m:
                name, buf = m.group(1), []
                continue
            if SNIP_END.match(line):
                out[(rel, name)] = "\n".join(buf).strip()
                name = None
                continue
            if name:
                buf.append(line)
    return out


def resolve(text: str, snippets: dict[tuple[str, str], str]) -> str:
    """Inline snippet includes and turn folded admonitions into a plain sub-heading."""
    lines, out, i = text.splitlines(), [], 0
    while i < len(lines):
        line = lines[i]
        m = INCLUDE.match(line)
        if m:
            key = (m.group(2), m.group(3))
            if key not in snippets:
                raise KeyError(f"missing snippet {key}")
            out.extend(snippets[key].splitlines())
            i += 1
            continue
        f = FOLDED.match(line)
        if f:  # ??? info "Buttons and settings" + an indented body
            out.append(f"**{f.group(1)}**")
            out.append("")
            i += 1
            while i < len(lines) and (lines[i].startswith("    ") or not lines[i].strip()):
                body = lines[i][4:] if lines[i].startswith("    ") else ""
                m2 = INCLUDE.match(body)
                if m2:
                    out.extend(snippets[(m2.group(2), m2.group(3))].splitlines())
                else:
                    out.append(body)
                i += 1
            continue
        out.append(line)
        i += 1
    return "\n".join(out)


def clean(text: str) -> str:
    text = TESTED_ON.sub("", text)
    text = COMMENT.sub("", text)
    text = IMAGE.sub("", text)
    text = LINK.sub(r"\1", text)
    text = re.sub(r"\n{3,}", "\n\n", text)
    return text.strip()


def page_order(ref_dir: Path) -> list[str]:
    """index.md first, then the pages in the order the index's table lists them."""
    index = (ref_dir / "index.md").read_text(encoding="utf-8")
    pages = re.findall(r"\]\(([a-z0-9-]+\.md)\)", index)
    return ["index.md"] + list(dict.fromkeys(p for p in pages if (ref_dir / p).exists()))


def curate_reference(book_dir: Path, edition: str, commit: str) -> list[dict]:
    ref_dir = Path(book_dir) / "docs" / "reference"
    snippets = load_snippets(Path(book_dir) / "snippets" / "reference")
    sections = []
    for page in page_order(ref_dir):
        raw = (ref_dir / page).read_text(encoding="utf-8")
        text = clean(resolve(raw, snippets))
        page_title, path, buf, cur_title = None, [], [], "Overview"

        def flush():
            body = "\n".join(buf).strip()
            if body:
                sid = f"bonsai-book/{edition}/reference/{page[:-3]}/{slug(cur_title) or 'overview'}"
                n = sum(1 for s in sections if s["id"].startswith(sid))
                sections.append({
                    "id": sid if n == 0 else f"{sid}-{n + 1}",
                    "source": "bonsai-book", "edition": edition, "commit": commit,
                    "page": f"docs/reference/{page}", "part": "Reference",
                    "title": cur_title,
                    "heading_path": [f"Reference · {page_title}"] + path,
                    "text": body,
                    "words": len(body.split()),
                    "licence": "CC BY-SA 4.0 (book text); GPL-3.0-or-later (text quoted from Bonsai's source)",
                })

        for line in text.splitlines():
            h = HEADING.match(line)
            if h and len(h.group(1)) == 1 and page_title is None:
                page_title = "About the Reference" if page == "index.md" else h.group(2)
                continue
            if h and len(h.group(1)) >= 2:
                flush()
                level = len(h.group(1))
                path = path[: level - 2] + [h.group(2)]
                cur_title, buf = " › ".join(path), []
                continue
            buf.append(line)
        flush()
    return sections


def write_sections(sections: list[dict], out: Path) -> None:
    out.parent.mkdir(parents=True, exist_ok=True)
    with open(out, "w", encoding="utf-8") as f:
        for s in sections:
            f.write(json.dumps(s, ensure_ascii=False) + "\n")
