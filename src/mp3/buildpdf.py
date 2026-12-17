"""Render the curated Bonsai book (the v1.4 section pack, cut by MP1's curation method) into one PDF, the data source for MP3.

The PDF is built once and committed; the pipeline then treats it like any other PDF. Building it
needs the optional `pdfbuild` extra (WeasyPrint, which needs Pango on the host).
"""

from __future__ import annotations

import hashlib
import html
import json
from pathlib import Path

CSS = """
@page { size: A4; margin: 22mm 20mm 22mm 20mm;
        @bottom-center { content: counter(page); font-size: 9pt; color: #555; } }
body { font-family: 'DejaVu Serif', serif; font-size: 10.5pt; line-height: 1.4; }
h1 { font-size: 20pt; page-break-before: always; margin-top: 0; }
h1.title { page-break-before: avoid; font-size: 26pt; margin-top: 60mm; }
h2 { font-size: 14pt; margin-top: 14pt; }
table { border-collapse: collapse; width: 100%; font-size: 9pt; margin: 6pt 0; }
th, td { border: 0.5pt solid #999; padding: 3pt 4pt; vertical-align: top; text-align: left; }
code, pre { font-family: 'DejaVu Sans Mono', monospace; font-size: 8.5pt; }
pre { white-space: pre-wrap; background: #f4f4f4; padding: 4pt; }
.admonition { border-left: 2pt solid #888; padding: 2pt 6pt; margin: 6pt 0; }
.admonition-title { font-weight: bold; margin: 0; }
.notice { font-size: 9.5pt; color: #333; margin-top: 20mm; }
"""


def _load_sections(path: Path) -> list[dict]:
    with open(path, encoding="utf-8") as f:
        return [json.loads(line) for line in f if line.strip()]


def build_html(sections: list[dict], notice: str, edition: str, commit: str) -> str:
    import markdown  # optional dependency

    md = markdown.Markdown(extensions=["tables", "fenced_code", "sane_lists", "admonition"])
    out = [
        "<html><head><meta charset='utf-8'><title>Bonsai BIM for Blender (curated, ",
        html.escape(edition),
        ")</title></head><body>",
        "<h1 class='title'>Bonsai BIM for Blender</h1>",
        f"<p>Curated edition {html.escape(edition)} (source commit {html.escape(commit)}), "
        "prepared as the data source for a retrieval experiment.</p>",
        "<div class='notice'>",
        md.convert(notice),
        "</div>",
    ]
    current_chapter = None
    for s in sections:
        chapter = s["heading_path"][0]
        if chapter != current_chapter:
            out.append(f"<h1>{html.escape(chapter)}</h1>")
            current_chapter = chapter
        out.append(f"<h2>{html.escape(s['title'])}</h2>")
        md.reset()
        out.append(md.convert(s["text"]))
    out.append("</body></html>")
    return "".join(out)


def build_pdf(sections_paths: list[Path], notice_path: Path, out_pdf: Path, commit: str = "910f455") -> str:
    """Render the chapters' sections, then the Reference's, into one PDF; return its SHA-256."""
    from weasyprint import CSS as WCSS
    from weasyprint import HTML

    sections = [s for p in sections_paths for s in _load_sections(Path(p))]
    edition = sections[0]["id"].split("/")[1] if sections else "unknown"
    notice = notice_path.read_text(encoding="utf-8")
    doc = build_html(sections, notice, edition, commit)
    out_pdf.parent.mkdir(parents=True, exist_ok=True)
    HTML(string=doc).write_pdf(out_pdf, stylesheets=[WCSS(string=CSS)])
    return hashlib.sha256(out_pdf.read_bytes()).hexdigest()
