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
#
# "eds" ("Zhou, Y. (eds.) Proceedings of ...") is one; "ed" is not, since "was ed." can end a sentence.
_ABBREVIATIONS = frozenset({"e.g", "i.e", "fig", "eq", "cf", "vs", "eds"})
# "No." / "Sec." are abbreviations only before a number ("No. 5", "Sec. 4"); "answer is no." and
# "5 sec." (seconds) end a sentence.
_NUMBER_ABBREVIATIONS = frozenset({"no", "sec"})
# ...or, when written capitalised ("Sec."/"No."), before an uppercase roman numeral ("Sec. IV"). The
# numeral must be a whole word, closed by whitespace or punctuation, so "Sec. IVY ..." splits. A lone
# "I" is also the pronoun, so it counts only when punctuation follows at once ("Sec. I," / "Sec. I.").
_ROMAN_NUMERAL = re.compile(r"(?:[IVXLC]{2,}|[VXLC])(?=[\s,.;:)\]!?]|$)|I(?=[,.;:)\]]|$)")
# These can also end a sentence ("... apples, etc." / "Smith et al."): they stay joined unless the
# next piece starts with an uppercase letter, which is read as a new sentence.
_TERMINAL_ABBREVIATIONS = frozenset({"al", "etc"})


_CLOSERS = "\"')]”’"
# Characters that may open the abbreviation word: `(e.g.`, `[Fig.`, `"Fig.`, `“Fig.`.
_OPENERS = "([\"'“‘"


def _strip_closers(segment: str) -> tuple[str, bool]:
    """Drop up to two trailing closers (the most `_SENT_RE` cuts after); say whether any went."""
    core = segment
    for _ in range(2):
        if core and core[-1] in _CLOSERS:
            core = core[:-1]
    return core, core != segment


def _ends_with_abbreviation(segment: str, following: str) -> bool:
    # "(Smith et al.)" / "(see Fig.)": the abbreviation sits before the closers.
    core, closed = _strip_closers(segment)
    if not core.endswith("."):
        return False
    words = core[:-1].rsplit(None, 1)  # last word only: keeps long merged runs linear
    word = words[-1].lstrip(_OPENERS) if words else ""  # "(e.g." / "[Fig." / '"Fig.'
    last = word.lower()
    if last in _ABBREVIATIONS:
        return True
    if last in _NUMBER_ABBREVIATIONS:
        if closed:  # a number or numeral never follows a closer directly: "(is no.) 5" ends
            return False
        # Roman numerals only after a capitalised "Sec."/"No.": "no." and "5 sec." end sentences.
        return following[:1].isdigit() or (
            word[:1].isupper() and _ROMAN_NUMERAL.match(following) is not None
        )
    return last in _TERMINAL_ABBREVIATIONS and not following[:1].isupper()


def _continues_after_closer(segment: str, following: str) -> bool:
    # `_SENT_RE` only rules out ASCII a-z after a closer; any other lowercase letter ("été") continues.
    # Without a closer the cut is the plain "terminator + space" one, which never looked at case.
    core, closed = _strip_closers(segment)
    return closed and following[:1].islower() and core.endswith((".", "!", "?"))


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
        if sentences and (
            _ends_with_abbreviation(sentences[-1], piece)
            or _continues_after_closer(sentences[-1], piece)
        ):
            sentences[-1] = f"{sentences[-1]} {piece}"
        else:
            sentences.append(piece)
    return sentences
