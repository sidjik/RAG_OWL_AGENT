"""Normalize model citation variants before selecting and numbering real sources."""

import re

_DASHES = r"\-‐‑‒–—−"
_SPACE = r"[\s\u200b\u200c\u200d\ufeff]*"
_MARKER = re.compile(
    r"[\[【]"
    + _SPACE
    + r"(S\d+(?:"
    + _SPACE
    + r"[,;"
    + _DASHES
    + r"]"
    + _SPACE
    + r"S?\d+)*)"
    + _SPACE
    + r"[\]】]"
)


def normalize_citations(text: str, valid: set[str]) -> str:
    def replace(match: re.Match) -> str:
        ids: list[str] = []
        for part in re.split(r"[,;]", match[1]):
            ends = [int(n) for n in re.findall(r"\d+", part)]
            if len(ends) == 1:
                candidates = [f"S{ends[0]}"]
            else:
                # Intersect with the registry instead of expanding an unbounded range.
                candidates = sorted(
                    (s for s in valid if ends[0] <= int(s[1:]) <= ends[1]),
                    key=lambda s: int(s[1:]),
                )
            ids.extend(s for s in candidates if s in valid and s not in ids)
        return " ".join(f"[{s}]" for s in ids)

    return _MARKER.sub(replace, text)


def remove_source_sections(text: str) -> str:
    """Remove model-written bibliographies, preserving subsequent answer sections."""
    lines = text.splitlines(keepends=True)
    result = []
    skip_level = None
    for line in lines:
        heading = re.match(r"^\s{0,3}(#{1,6})\s+(.+?)\s*$", line)
        title = heading[2] if heading else line.strip()
        title = re.sub(r"^\d+[.)]\s*", "", title).strip("* :\r\n")
        is_sources = bool(
            re.fullmatch(r"sources(?:\s+used)?|references|источники", title, re.IGNORECASE)
        )
        if skip_level is not None:
            if not heading or len(heading[1]) > skip_level:
                continue
            skip_level = None
        if is_sources:
            if not heading:
                break
            skip_level = len(heading[1])
            continue
        result.append(line)
    return "".join(result)
