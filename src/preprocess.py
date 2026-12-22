"""Text cleaning and dataset-level quality checks.

Every function here is deliberately small and testable: the cleaning report in
``reports/cleaning_report.json`` is produced by counting how many rows each
step removes, so every decision in the report has a number behind it.
"""
from __future__ import annotations

import html
import re
import unicodedata

import pandas as pd

HTML_TAG_RE = re.compile(r"<[^>]+>")
URL_RE = re.compile(r"(https?://\S+|www\.\S+)")
MULTISPACE_RE = re.compile(r"\s+")
NON_PRINTABLE_RE = re.compile(r"[\x00-\x08\x0b\x0c\x0e-\x1f]")
TOKEN_RE = re.compile(r"[A-Za-z']+")

# A short list of very frequent English words.  Used only as a cheap language
# heuristic for flagging reviews that are clearly not English.
EN_COMMON = set("""the and to of is it i this that was for you with have are on not
but they be as at so from my we your all just can if me like good one would
about there what which when out up get very much too more some any no
were been has had do did will would could should than then them these those
product products order ordered bought buy use used taste tastes flavor coffee
after before because while into over under again also only even still such
other same both each few most many own off our their his her its who whom
what when where why how am being been being there here then once
don't didn't doesn't isn't wasn't weren't can't couldn't won't wouldn't
it's i'm i've we've they're that's there's
""".split())

# Function words that are frequent in the languages that actually appear in
# this corpus (Spanish, German, French, Italian, Portuguese).  Used only to
# flag reviews that are clearly not English.
FOREIGN_COMMON = set("""que el la los las una por con para muy pero del este esto es son
und der die das ich nicht sehr aber auch ist mit fuer für ein eine einen dem den
le les des une pas tres très mais avec pour est dans il elle nous vous ils
che non per sono anche molto della delle degli questo questa
muito nao não mas com uma um os as do da dos das em eu voce você
""".split())


def strip_html_and_urls(text: str) -> str:
    """Remove HTML tags/entities and URLs, then collapse whitespace."""
    if not isinstance(text, str):
        return ""
    text = html.unescape(text)
    text = HTML_TAG_RE.sub(" ", text)
    text = URL_RE.sub(" ", text)
    text = NON_PRINTABLE_RE.sub(" ", text)
    return MULTISPACE_RE.sub(" ", text).strip()


def clean_text(text: str) -> str:
    """Normalise a review for modelling.

    Deliberately conservative: case folding is left to the vectoriser and
    stop-words are NOT removed here, because negation words ("not", "never",
    "n't") carry the sentiment signal and removing them is a classic mistake.
    """
    text = strip_html_and_urls(text)
    text = unicodedata.normalize("NFKC", text)
    # keep letters, digits, basic punctuation that carries sentiment (! ?)
    text = re.sub(r"[^0-9A-Za-z\u00C0-\u024F'!?.,;:()\- ]", " ", text)
    return MULTISPACE_RE.sub(" ", text).strip()


def english_score(text: str) -> float:
    """Fraction of tokens that are common English function words."""
    tokens = TOKEN_RE.findall(text.lower())
    if not tokens:
        return 0.0
    return sum(tok in EN_COMMON for tok in tokens) / len(tokens)


def foreign_score(text: str) -> float:
    """Fraction of tokens that are common function words of other languages."""
    tokens = TOKEN_RE.findall(text.lower())
    if not tokens:
        return 0.0
    return sum(tok in FOREIGN_COMMON for tok in tokens) / len(tokens)


def ascii_ratio(text: str) -> float:
    letters = [c for c in text if c.isalpha()]
    if not letters:
        return 0.0
    return sum(c.isascii() for c in letters) / len(letters)


def is_probably_english(text: str, min_words: int = 8) -> bool:
    """Cheap non-English filter, calibrated on this corpus.

    A review is flagged as non-English when it is long enough to judge AND
    either (a) it is dominated by another language's function words, or
    (b) it uses almost no English function words and a lot of non-ASCII
    letters.  Short reviews are always kept: they are too short to classify
    and usually still English ("Great product!").
    """
    words = text.split()
    if len(words) < min_words:
        return True
    en, fo = english_score(text), foreign_score(text)
    if fo >= 0.06 and fo > en:
        return False
    if en < 0.03 and ascii_ratio(text) < 0.90:
        return False
    return True
