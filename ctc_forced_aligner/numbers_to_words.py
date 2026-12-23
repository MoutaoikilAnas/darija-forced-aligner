#!/usr/bin/env python3
"""
numbers_to_words.py
-------------------
Writes the numbers of a transcript out as words before alignment.

Why: the MMS alignment model only knows letters (a-z and '), and uroman leaves
digits as digits. A word like "1792" therefore has nothing to align and is dropped
from the clip transcripts, although the speaker says it out loud. Writing it as
words ("ألف و سبعمية و تنين و تسعين") lets the model align it, and the clip text
matches what is spoken.

Darija (--lang ary) uses the rules and word tables below, with no extra dependency.
Other languages use the optional num2words package when it is installed.

Edit the tables to change a spelling.
"""

import re
from typing import List, Optional

# ---------------------------------------------------------------------------
# Darija word tables (edit spellings here)
# ---------------------------------------------------------------------------
ZERO = "صفر"

# 1-10 said alone. 2 alone is جوج.
UNITS = {
    1: "واحد", 2: "جوج", 3: "تلاتة", 4: "ربعة", 5: "خمسة",
    6: "ستة", 7: "سبعة", 8: "تمنية", 9: "تسعة", 10: "عشرة",
}

# Units in front of " و <tens>" (21, 22, 1792): 2 becomes تنين there.
UNITS_BEFORE_TENS = {**UNITS, 2: "تنين"}

TEENS = {
    11: "حضاش", 12: "طناش", 13: "تلطاش", 14: "ربعطاش", 15: "خمسطاش",
    16: "سطاش", 17: "سبعطاش", 18: "تمنطاش", 19: "تسعطاش",
}

TENS = {
    20: "عشرين", 30: "تلاتين", 40: "ربعين", 50: "خمسين",
    60: "ستين", 70: "سبعين", 80: "تمانين", 90: "تسعين",
}

HUNDREDS = {
    100: "مية", 200: "ميتين", 300: "تلتمية", 400: "ربعمية", 500: "خمسمية",
    600: "ستمية", 700: "سبعمية", 800: "تمنمية", 900: "تسعمية",
}

# Short unit forms used in front of آلاف (3000-10000): تلت آلاف ... عشر آلاف
UNITS_BEFORE_ALAF = {
    3: "تلت", 4: "ربع", 5: "خمس", 6: "ست", 7: "سبع",
    8: "تمن", 9: "تسع", 10: "عشر",
}

THOUSAND, TWO_THOUSAND, THOUSANDS = "ألف", "ألفين", "آلاف"
MILLION, BILLION = "مليون", "مليار"

AND = "و"              # joins the parts: ألف و سبعمية و تنين و تسعين
DECIMAL_POINT = "فاصلة"  # 2.5 -> جوج فاصلة خمسة
PERCENT = "فالمية"       # 50% -> خمسين فالمية

# Numbers longer than this (phone numbers, IDs) are read digit by digit.
MAX_DIGITS_AS_NUMBER = 12


# ---------------------------------------------------------------------------
# Darija integer -> words
# ---------------------------------------------------------------------------
def _below_100(n: int) -> List[str]:
    if n <= 10:
        return [UNITS[n]]
    if n < 20:
        return [TEENS[n]]
    tens, unit = (n // 10) * 10, n % 10
    if unit == 0:
        return [TENS[tens]]
    return [UNITS_BEFORE_TENS[unit], AND, TENS[tens]]


def _below_1000(n: int) -> List[str]:
    """Words for 1-999, as a list of parts to be joined with " و "."""
    parts = []
    hundreds, rest = (n // 100) * 100, n % 100
    if hundreds:
        parts.append([HUNDREDS[hundreds]])
    if rest:
        parts.append(_below_100(rest))
    return _join(parts)


def _join(parts: List[List[str]]) -> List[str]:
    words = []
    for i, p in enumerate(parts):
        if i:
            words.append(AND)
        words.extend(p)
    return words


def _thousands(k: int) -> List[str]:
    """Words for k * 1000, with 1 <= k <= 999."""
    if k == 1:
        return [THOUSAND]
    if k == 2:
        return [TWO_THOUSAND]
    if k <= 10:
        return [UNITS_BEFORE_ALAF[k], THOUSANDS]
    return _below_1000(k) + [THOUSAND]


def _big(k: int, word: str) -> List[str]:
    """Words for k millions or k billions: مليون, جوج مليون, تلاتة مليون ..."""
    if k == 1:
        return [word]
    return _below_1000(k) + [word]


def darija_number(n: int) -> str:
    """1792 -> 'ألف و سبعمية و تنين و تسعين'."""
    if n == 0:
        return ZERO
    if n < 0:
        raise ValueError("negative numbers are not supported")
    parts = []
    for scale, render in ((10**9, lambda k: _big(k, BILLION)),
                          (10**6, lambda k: _big(k, MILLION)),
                          (10**3, _thousands)):
        k, n = divmod(n, scale)
        if k:
            if k >= 1000:  # e.g. 1000 billions: say the count with the full rules
                parts.append(darija_number(k).split() + [BILLION])
            else:
                parts.append(render(k))
    if n:
        parts.append(_below_1000(n))
    return " ".join(_join(parts))


def darija_digits(digits: str) -> str:
    """Read a string of digits one by one: '0612' -> 'صفر ستة واحد جوج'."""
    return " ".join(ZERO if d == "0" else UNITS[int(d)] for d in digits)


# ---------------------------------------------------------------------------
# Finding numbers inside transcript words
# ---------------------------------------------------------------------------
ARABIC_INDIC = str.maketrans("٠١٢٣٤٥٦٧٨٩۰۱۲۳۴۵۶۷۸۹", "01234567890123456789")

# A whole word that is a number, maybe with punctuation around it:
#   "1792،"  "(100)"  "2.5"  "2,5"  "٢٫٥"  "50%"  "1,000"  "1990-2000"
# 1792 · 2.5 / 2,5 / 2،5 / ٢٫٥ (decimals) · 1,000 / 300.000 / 2.738.248 / 492،894 (thousands groups)
_NUMBER_CORE = r"\d+(?:[.,،٫]\d+)*"
# Also a number glued to a short Arabic prefix ("فـ2014", "و350", "ؤ1968،", "لـ18"),
# or after a word and a hyphen ("لهيليوم-4", "كريپتون-86،"). The prefix or word becomes its own word.
ARABIC_PREFIXES = r"(?:[وؤ]?ف?(?:بال|لل|ال|ب|ل|ك)|[وؤ]?ف|[وؤ])"
_WORD_RE = re.compile(
    r"^(?P<pre>[^\w%٪]*)"
    r"(?:(?P<ap>" + ARABIC_PREFIXES + r")ـ?|(?P<head>[^\W\d_]+)[-–])?"
    r"(?P<pct0>[%٪]?)"  # Arabic text often writes the percent sign first: %97
    r"(?P<num>" + _NUMBER_CORE + r"(?:[-–]" + _NUMBER_CORE + r")?)"
    r"(?P<pct>[%٪]?)"
    r"(?P<post>[^\w%٪]*)$"
)


def _say_number(text: str, say_int, say_digits, point: str) -> List[str]:
    """One number without sign or range: '1792', '2.5', '2,5', '1,000', '2.738.248', '0612'."""
    groups = re.split(r"([.,،٫])", text)
    nums, seps = groups[0::2], groups[1::2]
    whole, sep, frac = nums[0], None, None
    if len(nums) > 2 or (len(nums) == 2 and seps[0] in ".,،" and len(nums[1]) == 3 and nums[0] != "0"):
        # thousands groups: 1,000 · 300.000 · 2.738.248 · 492،894 (groups of exactly 3 digits after . , or ،);
        # a decimal part is written with 1, 2 or 4+ digits (2.5, 9.75) or with ٫
        if all(len(g) == 3 for g in nums[1:]) and len(nums[0]) <= 3:
            whole = "".join(nums)
        else:  # something like 2.15.40 (a time or a version): read it digit group by digit group
            return [w for i, g in enumerate(nums) for w in ([point] if i else []) + say_int(int(g)).split()]
    elif len(nums) == 2:
        sep, frac = seps[0], nums[1]
    if len(whole) > MAX_DIGITS_AS_NUMBER or (len(whole) > 1 and whole.startswith("0")):
        words = say_digits(whole).split()
    else:
        words = say_int(int(whole)).split()
    if sep:
        zeros = len(frac) - len(frac.lstrip("0"))  # 0.055: say the leading zeros of the decimal part
        words += point.split() + say_digits("0" * zeros).split() + (say_int(int(frac)).split() if frac.strip("0") else [])
    return words


def convert_word(word: str, lang: Optional[str] = "ary") -> List[str]:
    """
    Returns the words to use in place of `word`.
    A word that is not a number (or mixes letters and digits, like '3amal') is returned unchanged.
      '1792،' -> ['ألف', 'و', 'سبعمية', 'و', 'تنين', 'و', 'تسعين،']
    """
    say = _speller(lang)
    if say is None:
        return [word]
    m = _WORD_RE.match(word.translate(ARABIC_INDIC))
    if not m:
        return [word]
    say_int, say_digits, point, percent = say
    pieces = re.split(r"[-–]", m.group("num"))
    words: List[str] = []
    for i, piece in enumerate(pieces):
        if i:
            words.append("-")  # kept as written; it has no letters, so it is not aligned
        words += _say_number(piece, say_int, say_digits, point)
    if m.group("pct") or m.group("pct0"):
        words += percent.split()
    lead = m.group("ap") or m.group("head")
    if lead:
        words.insert(0, lead)
    words[0] = m.group("pre") + words[0]
    words[-1] = words[-1] + m.group("post")
    return words


# ---------------------------------------------------------------------------
# Languages
# ---------------------------------------------------------------------------
_warned = set()


def _warn_once(key: str, message: str):
    if key not in _warned:
        _warned.add(key)
        print(message)


def _num2words_speller(code: str):
    try:
        from num2words import num2words
    except ImportError:
        _warn_once("num2words", "[4] Numbers are left as digits (they will not be aligned): "
                                "install num2words to write them as words.")
        return None
    point = num2words(1.5, lang=code).split()[-2] if code == "en" else DECIMAL_POINT
    pct = {"en": "percent", "ar": "بالمئة", "fr": "pour cent"}.get(code, "%")
    return (lambda n: num2words(n, lang=code).replace("-", " ").replace(",", ""),
            lambda d: " ".join(num2words(int(c), lang=code) for c in d),
            point, pct)


def _speller(lang: Optional[str]):
    lang = (lang or "eng").lower()
    if lang in ("ary", "darija"):
        return (darija_number, darija_digits, DECIMAL_POINT, PERCENT)
    code = {"eng": "en", "en": "en", "english": "en", "ara": "ar", "arb": "ar",
            "fra": "fr", "fr": "fr"}.get(lang)
    if code is None:
        _warn_once(lang, f"[4] No number-to-words rules for '{lang}': numbers are left as digits.")
        return None
    return _num2words_speller(code)


def convert_text(text: str, lang: Optional[str] = "ary") -> str:
    """Converts every number in a text: 'على 100 سانت' -> 'على مية سانت'."""
    return " ".join(w for word in text.split() for w in convert_word(word, lang))


if __name__ == "__main__":
    import sys
    sentence = " ".join(sys.argv[1:]) or "من نهار 2 أبريل 1792، و مقسوم على 100 سانت."
    print(convert_text(sentence, "ary"))
