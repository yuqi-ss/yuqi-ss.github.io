"""Build the public design note from its maintained Markdown source."""

from __future__ import annotations

import hashlib
import html
import shutil
from pathlib import Path

from markdown_it import MarkdownIt


ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "_site"
SECTIONS = ["overview", "architecture", "sampling", "objectives", "optimization",
            "system", "data-resume", "metrics-validation", "changelog", "references"]


def build():
    original = (ROOT / "content/design.md").read_text(encoding="utf-8")
    source = original
    for marker, filename in (("ARCHITECTURE", "architecture"), ("EXPLORER", "explorer"), ("REWARD", "reward")):
        source = source.replace(f"<!-- {marker} -->", (ROOT / f"_includes/{filename}.html").read_text(encoding="utf-8"))
    md = MarkdownIt("commonmark", {"html": True}).enable("table")
    tokens = md.parse(source)
    toc = []
    for index, token in enumerate(tokens):
        if token.type == "heading_open" and token.tag == "h2":
            if len(toc) >= len(SECTIONS):
                raise ValueError("Add a stable section ID before adding a chapter")
            section_id = SECTIONS[len(toc)]
            token.attrSet("id", section_id)
            text = tokens[index + 1].content
            number, title = text.split(" · ", 1)
            toc.append(f'<a href="#{section_id}"><span class="toc-number">{html.escape(number)}</span>{html.escape(title)}</a>')
    if len(toc) != len(SECTIONS):
        raise ValueError("Document chapters and stable IDs disagree")
    body = md.renderer.render(tokens, md.options, {})
    body = body.replace("<table>", '<div class="table-wrap" tabindex="0" role="region" aria-label="可横向滚动的数据表"><table>')
    body = body.replace("</table>", "</table></div>")
    page = (ROOT / "_includes/layout.html").read_text(encoding="utf-8")
    replacements = {"CONTENT": body, "TOC": "\n".join(toc), "DATE": "2026-12-03",
                    "VERSION": "2026.12.r5", "HASH": hashlib.sha256(original.encode()).hexdigest()[:12]}
    for marker, value in replacements.items():
        page = page.replace("{{" + marker + "}}", value)
    if "{{" in page:
        raise ValueError("Unresolved template marker")
    OUT.mkdir(exist_ok=True)
    shutil.copytree(ROOT / "assets", OUT / "assets", dirs_exist_ok=True)
    (OUT / "index.html").write_text(page, encoding="utf-8")
    (OUT / "design.md").write_text(original, encoding="utf-8")
    (OUT / ".nojekyll").touch()
    print(f"Built {len(SECTIONS)} chapters → {OUT / 'index.html'}")


if __name__ == "__main__":
    build()
