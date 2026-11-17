"""Podział pliku źródłowego na sekcje (etapy) na podstawie komentarzy.

Sekcje są wyznaczane *w momencie uruchomienia* z aktualnej treści pliku, więc
dodanie / usunięcie / przesunięcie kodu nie wymaga żadnych zmian w module
pomiarowym.

Reguły (w kolejności priorytetu):

1. Jawne znaczniki — jeśli plik zawiera choć jeden komentarz postaci
   ``# %% Tytuł``, ``# @etap: Tytuł`` lub ``# @stage: Tytuł``, to *tylko* one
   wyznaczają granice sekcji.
2. W przeciwnym razie każdy blok komentarzy zajmujących całą linię (kolejne
   linie ``# ...``) rozpoczyna nową sekcję, a jej tytułem jest pierwsza
   "treściwa" linia bloku. Linie czysto dekoracyjne (``# -------``) oraz
   dyrektywy (``#!``, ``# -*- coding``, ``# noqa`` ...) są pomijane.
3. Kod przed pierwszym nagłówkiem trafia do sekcji ``(początek pliku)``
   (zwykle importy).
"""
from __future__ import annotations

import bisect
import io
import re
import tokenize
from dataclasses import dataclass
from pathlib import Path

_EXPLICIT_RE = re.compile(r"^#\s*(?:%%|@(?:stage|etap)\b\s*:?)\s*(.*)$", re.IGNORECASE)
_DECORATIVE_RE = re.compile(r"^[\s#\-=*_~+/\\|.:<>]*$")
_DIRECTIVE_RE = re.compile(
    r"^#\s*(!|-\*-|(type|noqa|pragma|pylint|fmt|isort|mypy|pyright|ruff)\b)", re.IGNORECASE
)
_STRIP_RE = re.compile(r"^[\s#\-=*~]+|[\s\-=*~]+$")
MAX_TITLE = 80

HEAD_TITLE = "(początek pliku)"
WHOLE_FILE_TITLE = "(cały plik)"


@dataclass(frozen=True)
class Section:
    index: int          # numer sekcji w pliku (0..n-1)
    title: str
    start_line: int     # pierwsza linia sekcji (linia nagłówka)
    end_line: int       # ostatnia linia sekcji (włącznie)


def _clean_title(text: str) -> str:
    title = _STRIP_RE.sub("", text).strip()
    if len(title) > MAX_TITLE:
        title = title[: MAX_TITLE - 1].rstrip() + "…"
    return title


def _full_line_comments(source: str) -> list[tuple[int, str]]:
    """Zwraca (nr_linii, tekst) dla komentarzy zajmujących całą linię."""
    comments: list[tuple[int, str]] = []
    try:
        for tok in tokenize.generate_tokens(io.StringIO(source).readline):
            if tok.type == tokenize.COMMENT and tok.line[: tok.start[1]].strip() == "":
                comments.append((tok.start[0], tok.string))
    except (tokenize.TokenError, SyntaxError, IndentationError):
        # Plik niepoprawny składniowo — prosty fallback liniowy.
        comments = [
            (i, line.strip())
            for i, line in enumerate(source.splitlines(), 1)
            if line.lstrip().startswith("#")
        ]
    return comments


class SectionMap:
    """Mapowanie numer linii -> sekcja dla jednego pliku."""

    def __init__(self, filename: str, sections: list[Section], mode: str):
        self.filename = filename
        self.sections = sections
        self.mode = mode  # "explicit" | "comments" | "none"
        self._starts = [s.start_line for s in sections]

    @classmethod
    def from_source(cls, filename: str, source: str) -> "SectionMap":
        n_lines = max(1, source.count("\n") + 1)
        comments = _full_line_comments(source)

        headers: list[tuple[int, str]] = []
        explicit = [(ln, _EXPLICIT_RE.match(txt.strip())) for ln, txt in comments]
        explicit = [(ln, m) for ln, m in explicit if m]
        if explicit:
            mode = "explicit"
            for ln, m in explicit:
                headers.append((ln, _clean_title(m.group(1)) or f"Etap (linia {ln})"))
        else:
            mode = "comments"
            block_start = None
            block_title = None
            prev_line = -10
            for ln, txt in comments:
                if ln != prev_line + 1:  # nowy blok komentarzy
                    if block_start is not None and block_title:
                        headers.append((block_start, block_title))
                    block_start, block_title = ln, None
                prev_line = ln
                if block_title is None and not _DIRECTIVE_RE.match(txt.strip()) \
                        and not _DECORATIVE_RE.match(txt):
                    block_title = _clean_title(txt)
            if block_start is not None and block_title:
                headers.append((block_start, block_title))
            if not headers:
                mode = "none"

        sections: list[Section] = []
        if not headers:
            sections.append(Section(0, WHOLE_FILE_TITLE, 1, n_lines))
        else:
            if headers[0][0] > 1:
                headers.insert(0, (1, HEAD_TITLE))
            for i, (ln, title) in enumerate(headers):
                end = headers[i + 1][0] - 1 if i + 1 < len(headers) else n_lines
                sections.append(Section(i, title, ln, max(ln, end)))
        return cls(filename, sections, mode)

    @classmethod
    def from_file(cls, filename: str) -> "SectionMap":
        try:
            with tokenize.open(filename) as fh:  # respektuje deklarację kodowania
                source = fh.read()
        except (OSError, SyntaxError, UnicodeDecodeError):
            source = ""
        return cls.from_source(filename, source)

    def section_for_line(self, line: int) -> Section:
        idx = bisect.bisect_right(self._starts, line) - 1
        return self.sections[max(0, idx)]

    @property
    def short_name(self) -> str:
        return Path(self.filename).name
