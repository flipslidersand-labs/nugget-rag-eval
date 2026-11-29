"""Sentence-level splitter for nugget extraction."""

import re

# CJK terminators split even without trailing whitespace; ASCII terminators need it,
# so decimals ("0.5", "88.3%") and "Fig.2" are not cut. A run of CJK terminators ("！！",
# "？！", "。。") is one sentence end: the cut goes after the last one, so no sentence is
# just a symbol.
#
# An ASCII terminator may be followed by up to two closing quotes/brackets before the space
# (`"stop." Then`, `(see Smith.) The`, `("x.") Then`). re has no variable-width lookbehind, so
# one and two closers are two alternatives. After a closer, a lowercase continuation is the same
# sentence (`"Why?" he asked.`), so the cut needs a non-lowercase start.
_SENT_RE = re.compile(
    r"(?<=[。！？])(?![。！？])\s*"
    r"|(?<=[.!?])\s+"
    r"|(?<=[.!?][\"')\]”’])\s+(?![\sa-z])"
    r"|(?<=[.!?][\"')\]”’][\"')\]”’])\s+(?![\sa-z])"
)

# Closing brackets/quotes that follow a CJK terminator belong to that sentence: the split at
# "。" would otherwise leave "」と述べた。" as a fragment (#304).
_LEADING_CLOSERS = re.compile(r"[」』）)】\]〕》〉｝}”’]+")

# A segment ending in one of these (case-insensitive) + "." is not a sentence end (#283).
_ABBREVIATIONS = frozenset({"e.g", "i.e", "fig", "eq", "cf", "vs"})
# "No." / "Sec." are abbreviations only before a number ("No. 5", "Sec. 4"); "answer is no." and
# "5 sec." (seconds) end a sentence.
_NUMBER_ABBREVIATIONS = frozenset({"no", "sec"})
# These can also end a sentence ("... apples, etc." / "Smith et al."): they stay joined unless the
# next piece starts with an uppercase letter, which is read as a new sentence.
_TERMINAL_ABBREVIATIONS = frozenset({"al", "etc"})


def _ends_with_abbreviation(segment: str, following: str) -> bool:
    if not segment.endswith("."):
        return False
    words = segment[:-1].rsplit(None, 1)  # last word only: keeps long merged runs linear
    last = words[-1].lstrip("([").lower() if words else ""  # "(e.g." / "[Fig."
    if last in _ABBREVIATIONS:
        return True
    if last in _NUMBER_ABBREVIATIONS:
        return following[:1].isdigit()
    return last in _TERMINAL_ABBREVIATIONS and not following[:1].isupper()


def split_sentences(text: str) -> list[str]:
    """Split text into sentences. Simple regex-based, no external deps."""
    pieces = [s.strip() for s in _SENT_RE.split(text.strip()) if s.strip()]
    sentences: list[str] = []
    for piece in pieces:
        closers = _LEADING_CLOSERS.match(piece)
        if closers and sentences:
            sentences[-1] += closers.group()
            piece = piece[closers.end() :].strip()
            if not piece:
                continue
        if sentences and _ends_with_abbreviation(sentences[-1], piece):
            sentences[-1] = f"{sentences[-1]} {piece}"
        else:
            sentences.append(piece)
    return sentences
