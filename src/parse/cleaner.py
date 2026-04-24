"""HTML-to-text conversion for 10-K filings.

Goal: produce plain text suitable for regex-based section detection, with
paragraph structure preserved but HTML noise (tables of numbers, XBRL tags,
navigation links) removed.

Handles common filer patterns including Workiva (Wdesk), which uses deeply
nested <div> structures without natural paragraph breaks.
"""
from __future__ import annotations

import re

from bs4 import BeautifulSoup, NavigableString


# Block-level tags that should force a newline in the output text
_BLOCK_TAGS = {
    "p", "div", "br", "li", "tr", "h1", "h2", "h3", "h4", "h5", "h6",
    "section", "article", "header", "footer", "hr",
    "table", "blockquote", "pre",
}

_WHITESPACE_RE = re.compile(r"[ \t\xa0]+")
_NEWLINES_RE = re.compile(r"\n{3,}")

# Strip SEC SGML wrapper that Workiva-produced filings leave in place
_SGML_WRAPPER_RE = re.compile(
    r"^<DOCUMENT>.*?<TEXT>", re.DOTALL | re.IGNORECASE
)
_SGML_CLOSE_RE = re.compile(
    r"</TEXT>\s*</DOCUMENT>\s*$", re.DOTALL | re.IGNORECASE
)


def _strip_sgml_wrapper(html: str) -> str:
    """Remove SEC's SGML <DOCUMENT><TEXT>...</TEXT></DOCUMENT> wrapper."""
    html = _SGML_WRAPPER_RE.sub("", html, count=1)
    html = _SGML_CLOSE_RE.sub("", html, count=1)
    return html


def html_to_text(html: str) -> str:
    """Convert 10-K HTML to plain text.

    - Strips SEC SGML wrapper if present
    - Removes scripts, styles, XBRL tags
    - Inserts newlines at block-tag boundaries (before and after)
    - Preserves paragraph structure for regex-based section detection
    - Normalizes whitespace but keeps blank lines as paragraph separators
    """
    html = _strip_sgml_wrapper(html)

    soup = BeautifulSoup(html, "lxml")

    # Drop non-content tags entirely
    for tag in soup(["script", "style", "head", "meta", "link"]):
        tag.decompose()

    # XBRL inline tags: unwrap (keep text content, drop the tag)
    for tag in soup.find_all(True):
        name = tag.name or ""
        if name.startswith(("ix:", "xbrli:", "us-gaap:")):
            tag.unwrap()

    # For every block-level tag, insert newlines BEFORE and AFTER the tag.
    # This is more reliable than appending text nodes inside the tag, which
    # doesn't always produce newlines on .get_text() with nested structures.
    for tag in soup.find_all(_BLOCK_TAGS):
        tag.insert_before(NavigableString("\n"))
        tag.insert_after(NavigableString("\n"))

    text = soup.get_text()

    # Normalize: collapse horizontal whitespace, limit consecutive blank lines
    text = _WHITESPACE_RE.sub(" ", text)
    text = _NEWLINES_RE.sub("\n\n", text)

    # Strip leading/trailing whitespace per line
    text = "\n".join(line.strip() for line in text.splitlines())

    return text.strip()


def word_count(text: str) -> int:
    """Count word-like tokens."""
    return len(re.findall(r"\b\w+\b", text))