"""Validate publishable files, navigation and accidental private-data exposure."""

from __future__ import annotations

import json
import re
from html.parser import HTMLParser
from pathlib import Path
from urllib.parse import unquote, urlsplit


ROOT = Path(__file__).resolve().parents[1]
SITE = ROOT / "_site"
TEXT_SUFFIXES = {".html", ".md", ".css", ".js", ".json", ".svg", ".txt"}
PRIVATE = re.compile(r"(?:/cpfs\d+/|/home/|trki_|gh[pousr]_[A-Za-z0-9]|github_pat_|192\.168\.)")
SECRET = re.compile(r"(?i)(?:api_key|password)\s*[:=]\s*['\"][^'\"]+")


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


def _check_page(path, expect_title=False):
    source = path.read_text(encoding="utf-8")
    page = Page()
    page.feed(source)
    if expect_title:
        assert len(page.headings) == 1, "Exactly one page title is required"
    assert len(page.ids) == len(set(page.ids)), f"Duplicate HTML IDs in {path}"
    base = path.parent
    for link in page.links:
        parsed = urlsplit(link)
        if parsed.scheme or parsed.netloc:
            assert parsed.scheme == "https", f"Unexpected external protocol: {link}"
            continue
        if parsed.path:
            target = (base / unquote(parsed.path)).resolve()
            assert target.is_relative_to(SITE.resolve()) and target.is_file(), f"Missing asset: {link}"
        elif parsed.fragment:
            assert parsed.fragment in page.ids, f"Broken document anchor: {link}"
    return page, source


def _compare_assets(page_dir):
    html = (page_dir / "index.html").read_text(encoding="utf-8")
    line = next(l for l in html.splitlines() if l.startswith("const D="))
    data = json.loads(line[len("const D="):].split(",N=", 1)[0])
    missing = []
    for pair in data["pairs"]:
        for key in ("init_image", "original_image", "chosen", "rejected"):
            rel = pair.get(key)
            if rel and not (page_dir / rel).is_file():
                missing.append(rel)
    for sheet in data.get("sheets") or []:
        if not (page_dir / sheet).is_file():
            missing.append(sheet)
    assert not missing, f"Missing compare assets: {missing[:5]}"
    return len(data["pairs"])


def _match_assets(page_dir):
    text = (page_dir / "pairs.js").read_text(encoding="utf-8")
    pairs = json.loads(text.split("=", 1)[1].strip().rstrip(";"))
    missing = []
    for pair in pairs:
        for side in ("s", "f"):
            item = pair[side]
            srcs = [item.get("init")]
            for key in ("cam_head", "cam_left_wrist", "cam_right_wrist", "display"):
                frame = item.get(key) or {}
                srcs.append(frame.get("src") if isinstance(frame, dict) else None)
            for src in srcs:
                if src and not (page_dir / src).is_file():
                    missing.append(src)
    assert not missing, f"Missing match assets: {missing[:5]}"
    return len(pairs)


def check():
    root = (SITE / "index.html").read_text(encoding="utf-8")
    assert "GoalWAM-RL" not in root and "<h1" not in root, "Root page must stay empty"
    page, source = _check_page(SITE / "goalwam-rl" / "index.html", expect_title=True)
    _check_page(SITE / "roborm_pilot" / "index.html")
    _check_page(SITE / "roborm-match" / "index.html")
    n_compare = _compare_assets(SITE / "roborm_pilot")
    n_match = _match_assets(SITE / "roborm-match")
    for path in SITE.rglob("*"):
        if not path.is_file() or path.suffix.lower() not in TEXT_SUFFIXES:
            continue
        data = path.read_text(encoding="utf-8")
        assert not PRIVATE.search(data), f"Private material in {path}"
        assert not SECRET.search(data), f"Credential-like value in {path}"
    assert "{{" not in source and "<!-- ARCHITECTURE -->" not in source
    assert 'lang="zh-CN"' in source and "prefers-reduced-motion" in (SITE / "goalwam-rl" / "assets/style.css").read_text()
    print(f"Validated {len(page.ids)} IDs, {len(page.links)} links, {n_compare} compare pairs, {n_match} match pairs")


if __name__ == "__main__":
    check()
