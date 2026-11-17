"""Validate publishable files, navigation and accidental private-data exposure."""

from __future__ import annotations

import re
from html.parser import HTMLParser
from pathlib import Path
from urllib.parse import unquote, urlsplit


ROOT = Path(__file__).resolve().parents[1]
SITE = ROOT / "_site"


class Page(HTMLParser):
    def __init__(self):
        super().__init__()
        self.ids, self.links, self.headings = [], [], []

    def handle_starttag(self, tag, attrs):
        attrs = dict(attrs)
        if "id" in attrs:
            self.ids.append(attrs["id"])
        for attribute in ("href", "src"):
            if attribute in attrs:
                self.links.append(attrs[attribute])
        if tag == "h1":
            self.headings.append(tag)


def check():
    source = (SITE / "index.html").read_text(encoding="utf-8")
    page = Page()
    page.feed(source)
    assert len(page.headings) == 1, "Exactly one page title is required"
    assert len(page.ids) == len(set(page.ids)), "Duplicate HTML IDs"
    for link in page.links:
        parsed = urlsplit(link)
        if parsed.scheme or parsed.netloc:
            assert parsed.scheme == "https", f"Unexpected external protocol: {link}"
            continue
        if parsed.path:
            path = (SITE / unquote(parsed.path)).resolve()
            assert path.is_relative_to(SITE.resolve()) and path.is_file(), f"Missing asset: {link}"
        elif parsed.fragment:
            assert parsed.fragment in page.ids, f"Broken document anchor: {link}"
    for path in SITE.rglob("*"):
        if not path.is_file():
            continue
        data = path.read_text(encoding="utf-8")
        assert not re.search(r"(?:/cpfs\d+/|/home/|trki_|gh[pousr]_[A-Za-z0-9]|github_pat_|192\.168\.)", data), f"Private material in {path}"
        assert not re.search(r"(?i)(?:api_key|password)\s*[:=]\s*['\"][^'\"]+", data), f"Credential-like value in {path}"
    assert "{{" not in source and "<!-- ARCHITECTURE -->" not in source
    assert 'lang="zh-CN"' in source and "prefers-reduced-motion" in (SITE / "assets/style.css").read_text()
    print(f"Validated {len(page.ids)} IDs, {len(page.links)} links, publishable files and private-data checks")


if __name__ == "__main__":
    check()
