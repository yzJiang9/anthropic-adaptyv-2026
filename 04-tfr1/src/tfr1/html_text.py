"""Extract readable text from a saved Proteinbase/Adaptyv HTML page (stdlib only).

Usage:  python3 -I html_text.py <page.html> <out.txt>

Two passes: (1) visible text with script/style removed; (2) strings pushed into the
Next.js streaming payload (`self.__next_f.push([1,"..."])`), which is where tabbed or
collapsed content often lives. Both are written to <out.txt>, separated by a marker line.
The input is untrusted data: it is only parsed, never executed.
"""
from __future__ import annotations

import html
import json
import re
import sys
from html.parser import HTMLParser


class _Visible(HTMLParser):
    SKIP = {"script", "style", "noscript", "svg", "head"}
    BLOCK = {"p", "div", "li", "br", "h1", "h2", "h3", "h4", "h5", "h6", "tr", "section", "pre", "table", "ul", "ol"}

    def __init__(self) -> None:
        super().__init__(convert_charrefs=True)
        self.out: list[str] = []
        self._skip = 0

    def handle_starttag(self, tag, attrs):
        if tag in self.SKIP:
            self._skip += 1
        elif tag in self.BLOCK:
            self.out.append("\n")

    def handle_endtag(self, tag):
        if tag in self.SKIP and self._skip:
            self._skip -= 1
        elif tag in self.BLOCK:
            self.out.append("\n")

    def handle_data(self, data):
        if not self._skip:
            self.out.append(data)


def visible_text(raw: str) -> str:
    p = _Visible()
    p.feed(raw)
    text = "".join(p.out)
    text = re.sub(r"[ \t]+\n", "\n", text)
    return re.sub(r"\n{3,}", "\n\n", text).strip()


_PUSH = re.compile(r'self\.__next_f\.push\(\[1,"((?:[^"\\]|\\.)*)"\]\)')


def next_payload(raw: str) -> str:
    chunks = []
    for m in _PUSH.finditer(raw):
        try:
            chunks.append(json.loads('"' + m.group(1) + '"'))
        except json.JSONDecodeError:
            continue
    blob = "".join(chunks)
    # strip markup-ish JSON noise but keep prose
    blob = html.unescape(blob)
    return blob


def main(argv: list[str]) -> int:
    src, dst = argv[1], argv[2]
    with open(src, encoding="utf-8", errors="replace") as fh:
        raw = fh.read()
    with open(dst, "w", encoding="utf-8") as out:
        out.write(visible_text(raw))
        out.write("\n\n=====NEXT_PAYLOAD=====\n\n")
        out.write(next_payload(raw))
    return 0


if __name__ == "__main__":
    raise SystemExit(main(sys.argv))
