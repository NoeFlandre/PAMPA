"""The numbers of a sentence and of its translation, and whether the translation gives another one.

A plain comparison is wrong half of the time: ``2,5`` is ``2.5`` in English, ``15:30`` is 3:30 pm, ``XVI`` is
16, and the year 1386 of the Persian calendar is 2007. So a number of the source counts as changed only when
none of these ways of writing it is in the English, and the English holds a number that the source does not
explain.
"""

import re
import unicodedata
from collections.abc import Iterator
from dataclasses import dataclass
from functools import cached_property
from itertools import pairwise

DIGITS = {
    char: str(unicodedata.digit(char))
    for char in map(chr, range(0x660, 0x1FBFA))
    if unicodedata.category(char) == "Nd"
}
_SIGNS = {"\u2019": "'", "\u066b": ".", "\u066c": ",", "\u060c": ",", "\uff0c": ",", "\uff0e": "."}
_SPACES = dict.fromkeys("\u00a0\u202f\u2009", " ")
_NOTHING = dict.fromkeys("²³¹⁰⁴⁵⁶⁷⁸⁹₀₁₂₃₄₅₆₇₈₉\u00ad\u200b\u200e\u200f", "")
_PLAIN = str.maketrans(DIGITS | _SIGNS | _SPACES | _NOTHING)
_SQUARED = re.compile(r"(?i)(?<![a-z\u0430-\u044f])((?:[kcmdh]?m|к?м|кв|sq|co|h)\s?)[23](?!\d)")  # km2, m 3
_NUMBER = re.compile(r"\d+(?:(?:[.,']|(?<!\d{4}) (?=\d{3}(?!\d)))\d+)*")  # 1 234,5 is one, 1914 100 is two
_ROMAN = re.compile(r"\b(?=[IVXLCDM])M{0,3}(?:CM|CD|D?C{0,3})(?:XC|XL|L?X{0,3})(?:IX|IV|V?I{0,3})\b")
_ROMAN_VALUES = {"I": 1, "V": 5, "X": 10, "L": 50, "C": 100, "D": 500, "M": 1000}
# 1700-tallet, 1700-luku
_SCANDINAVIAN_CENTURY = re.compile(r"(?i)(?<!\d)(\d{1,2})00\s?[-\u2011\u2013]?\s?(?:tal|lu[vk]u|lukuj)")
_ENGLISH_ORDINAL = re.compile(r"(?i)\b(\d{1,2})(?:st|nd|rd|th)\b")
_IMPERIAL = re.compile(
    r"(?i)[\s)-]*(?:feet|foot|ft|miles?|mi|acres?|inch(?:es)?|in|pounds|lbs?|yards?|sq(?:uare)?|°?\s?F)\b"
)
_WORD = re.compile(r"[a-z']+")
# 4万5,360 is 45,360, and 1억 5,000만 is 15,000만. Each unit is ten thousand of the one below.
_TEN_THOUSANDS = re.compile(
    r"([\d,]*\d)"
    r"(?:[万萬만](?=\d| \d,\d{3}(?!\d))|[億亿억](?= ?[\d,]+[万萬만])|[兆조](?= ?[\d,]+[億亿억]))"
    r" ?([\d,]+)"
)
_THOUSANDS = re.compile(r"(?<=[万萬만])(\d)[千천]")  # 2万8千
_LOOSE_COMMA = re.compile(r"(?<=\d) , (?=\d{3}(?!\d))")  # 18 , 225
EAST_ASIAN = ("Hans", "Hant", "Jpan", "Hang")
_ONE_THOUSANDS = re.compile(r"[1-9]\d{0,2}\D\d{3}")  # 12,345
_THOUSAND = 3  # digits between two thousands separators

_ONES = (
    "one two three four five six seven eight nine ten eleven twelve thirteen fourteen fifteen sixteen "
    "seventeen eighteen nineteen"
)
_ORDINALS = (
    "first second third fourth fifth sixth seventh eighth ninth tenth eleventh twelfth thirteenth fourteenth "
    "fifteenth sixteenth seventeenth eighteenth nineteenth"
)
_TENS = "ten twenty thirty forty fifty sixty seventy eighty ninety"
_DECADES = "tens twenties thirties forties fifties sixties seventies eighties nineties"
_MONTHS = (
    "january february march april may june july august september october november december",
    "jan feb mar apr may jun jul aug sep oct nov dec",
)
_WORDS: dict[str, int] = {
    **{word: value for names in (_ONES, _ORDINALS, *_MONTHS) for value, word in enumerate(names.split(), 1)},
    **{word: value * 10 for names in (_TENS, _DECADES) for value, word in enumerate(names.split(), 1)},
    **dict.fromkeys(("a", "an", "once"), 1),
    **dict.fromkeys(("twice", "double", "both"), 2),
    **dict.fromkeys(("hundred", "hundredth"), 100),
    "half": 5,  # 1.5
    "dozen": 12,
    "twentieth": 20,
    "quarter": 25,
    "thirtieth": 30,
    "thousand": 1000,
    "million": 10**6,
}


def _with_ten_thousands(match: re.Match[str]) -> str:
    return str(int(match[1].replace(",", "")) * 10_000 + int(match[2].replace(",", "") or 0))


def plain(text: str) -> str:
    """``text`` with the digits of every script as 0 to 9, and without the 2 of km2."""
    written = _LOOSE_COMMA.sub(",", _SQUARED.sub(r"\1", text.translate(_PLAIN)))
    return _TEN_THOUSANDS.sub(_with_ten_thousands, _THOUSANDS.sub(r"\g<1>000", written))


def _strip(digits: str) -> str:
    return digits.lstrip("0") or "0"


def _decimal(whole: str, part: str) -> str:
    return f"{_strip(whole)}.{part}".rstrip("0").rstrip(".")


def _one_separator(whole: str, separator: str, part: str) -> set[str]:
    joined, decimal = _strip(whole + part), _decimal(whole, part)
    if separator == " ":
        return {joined}
    if separator == "'":
        return {joined, decimal}
    thousands = _ONE_THOUSANDS.fullmatch(f"{whole}{separator}{part}")
    return {joined, decimal} if thousands else {decimal}


def _alike(middle: list[str], separators: list[str]) -> bool:
    """The groups between the first and the last have three digits, and the same separator before them."""
    return {len(group) for group in middle} == {_THOUSAND} and len(set(separators)) == 1


def _many_separators(groups: list[str], separators: list[str]) -> set[str]:
    first, *middle, last = groups
    if not _alike(middle, separators[:-1]):
        return set()
    if separators[-1] != separators[0]:
        return {_decimal(first + "".join(middle), last)}
    return {_strip("".join(groups))} if len(last) == _THOUSAND >= len(first) else set()


@dataclass(frozen=True)
class Number:
    """A number as it is written in a text."""

    text: str
    end: int  # where it stops in the text

    @cached_property
    def groups(self) -> list[str]:
        """Its digits between separators."""
        return [str(group) for group in re.split(r"\D", self.text)]

    @cached_property
    def digits(self) -> str:
        """All its digits, without the zeros in front."""
        return _strip("".join(self.groups))

    @cached_property
    def parts(self) -> list[str]:
        """Its ``groups``, without the zeros in front."""
        return [_strip(group) for group in self.groups]

    @cached_property
    def values(self) -> set[str]:
        """What it can be worth, whatever the separators mean. None for a date or a code."""
        separators = [char for char in self.text if not char.isdigit()]
        if not separators:
            return {self.digits}
        if len(separators) == 1:
            return _one_separator(self.groups[0], separators[0], self.groups[1])
        return _many_separators(self.groups, separators)

    @property
    def long(self) -> bool:
        """Two digits or more: a single one is often a word, or a list's number."""
        return sum(map(len, self.groups)) > 1


class Numbers:
    """The numbers of a text (``plain``)."""

    def __init__(self, text: str) -> None:
        self.text = text
        self.found = [Number(match.group(), match.end()) for match in _NUMBER.finditer(text)]
        self.digits = [number.digits for number in self.found]

    @cached_property
    def written(self) -> list[str]:
        """The numbers as they are written, in order."""
        return sorted(number.text for number in self.found)

    @cached_property
    def parts(self) -> set[str]:
        """The parts of each number."""
        return {part for number in self.found for part in number.parts}

    @cached_property
    def split(self) -> dict[str, list[str]]:
        """The parts of each number, by its digits."""
        return {number.digits: number.parts for number in self.found}

    @cached_property
    def whole(self) -> set[str]:
        """The digits of each number, without the zeros at both ends."""
        return {digits.strip("0") for digits in self.digits}

    @cached_property
    def significant(self) -> set[str]:
        """The digits of each number and of its parts, without the zeros at both ends."""
        return {digits.strip("0") for digits in (*self.digits, *self.parts)} - {""}

    @cached_property
    def words(self) -> set[str]:
        """The numbers that the English says in words, and those of its months."""
        return {str(_WORDS[word]) for word in _WORD.findall(self.text.lower()) if word in _WORDS}

    @cached_property
    def romans(self) -> set[str]:
        """The Roman numerals."""
        return {_roman(numeral) for numeral in _ROMAN.findall(self.text) if numeral}


def _roman(numeral: str) -> str:
    values = [_ROMAN_VALUES[letter] for letter in numeral]
    return str(sum(-value if value < after else value for value, after in pairwise([*values, 0])))


def _glued(source: Numbers, english: Numbers) -> set[tuple[str, str, str]]:
    """The numbers of the English that are two of the source in a row: ``1883-1940`` written ``18831940``.

    With those two. ``9:30`` written ``9.30`` keeps its separator.
    """
    return {
        (joined, a.digits, b.digits)
        for a, b in pairwise(source.found)
        if (joined := a.digits + "".join(b.groups)) not in source.digits
        and joined in english.split
        and english.split[joined] not in ([a.digits, b.digits], [*a.parts, *b.parts])
    }


def _point_moved(source: Numbers, english: Numbers, language: str) -> bool:
    """The English has the digits of a number, but never its value: 13.164813 written 13,164,813.

    East Asian texts are left out: 1.1234万 is 11,234.
    """
    return not language.endswith(EAST_ASIAN) and any(
        _only_moved(number, english) for number in source.found if number.values
    )


def _only_moved(number: Number, english: Numbers) -> bool:
    same = [other.values for other in english.found if other.digits == number.digits]
    return bool(same) and all(same) and number.values.isdisjoint(set().union(*same))


def _centuries(source: Numbers) -> set[str]:
    return set(_SCANDINAVIAN_CENTURY.findall(source.text))


def _right_centuries(source: Numbers) -> set[str]:
    return {str(int(century) + 1) for century in _centuries(source)}


def _wrong_century(source: Numbers, english: Numbers) -> bool:
    """``1700-tallet``, the years from 1700 on, written "17th century": it is the 18th."""
    before = _centuries(source)
    right = _right_centuries(source)
    written = set(_ENGLISH_ORDINAL.findall(english.text))
    return bool((before & written) - right) and not right <= written


def _calendars(value: int, language: str) -> Iterator[int]:
    """The year ``value`` in our calendar, for the languages that also use another one."""
    offsets = {
        "pes": (621, 622, 579),
        "prs": (621, 622),
        "pbt": (621, 622),
        "ckb": (621, 622),
        "azb": (621, 622),
    }
    offsets |= {"amh": (7, 8), "tir": (7, 8), "tha": (-543,)}
    eras = (1867, 1911, 1925, 1988, 2018)  # Meiji, Taisho and the Republic of China, Showa, Heisei, Reiwa
    yield from (value + offset for offset in offsets.get(language[:3], ()))
    yield from (value + era for era in eras if language.endswith(EAST_ASIAN))


def _other_ways(number: Number, language: str) -> set[str]:
    """Other ways to write ``number``: a short year, an hour on 12 or 24, a year of another calendar.

    Italian also writes ``'800`` for the 1800s.
    """
    value = int(number.digits)
    is_year = 1000 <= value < 2100  # noqa: PLR2004
    ways = {value % 100} if is_year else {value + 1000, value + 1900, value + 2000}
    hour = int(number.groups[0]) if int(number.groups[0]) <= 24 else 0  # noqa: PLR2004  (hours)
    return {str(way) for way in (*ways, (hour - 12) % 12 or 12, *_calendars(value, language))}


def _rounded(a: str, b: str) -> bool:
    """``b`` is ``a`` with other decimals at the end, fewer most of the time."""
    decimals = min(len(value.partition(".")[2]) for value in (a, b))
    return "." in a and len(b.strip("0.")) > 1 and abs(float(a) - float(b)) < 10**-decimals


def _is_rounded(number: Number, english: Numbers) -> bool:
    others = {value for other in english.found for value in other.values}
    return any(_rounded(a, b) for a in number.values for b in others)


def _lost(number: Number, english: Numbers, language: str) -> bool:
    """No way of writing ``number`` is in the English."""
    known = english.parts | english.words | set(english.digits)
    return number.long and not (
        known.issuperset(number.parts)
        or _written_in(number, english.whole)
        or known & {number.digits, *_other_ways(number, language)}
        or _is_rounded(number, english)
    )


def _written_in(number: Number, significant: set[str]) -> bool:
    """Whether its digits are there, whatever the zeros at both ends: 5 for 5,000."""
    return number.digits.strip("0") in significant


def _year_parts(year: str) -> set[str]:
    """What the source can hold of a ``year``: its last two digits, or its century (the 1970s, the 20th)."""
    return {year[2:].lstrip("0"), str(int(year[:2]) + 1)} if re.fullmatch(r"\d{4}", year) else set()


def _new(number: Number, source: Numbers) -> bool:
    """Nothing in the source explains ``number``, which the English gives."""
    known = {*source.digits, *source.romans, *_centuries(source), *_right_centuries(source)}
    return len(number.digits) > 1 and not (
        number.digits in known
        or source.parts.issuperset(number.parts)
        or _written_in(number, source.significant)
        or _year_parts(number.text) & source.parts
    )


def new_numbers(source: Numbers, english: Numbers) -> list[Number]:
    """The numbers of the English that the source does not explain, those glued together left out."""
    glued = {pair[0] for pair in _glued(source, english)}
    return [number for number in english.found if number.digits not in glued and _new(number, source)]


def _explained(source: Numbers, english: Numbers) -> set[str]:
    """The numbers of the source that ``_glued`` or ``_wrong_century`` looks at."""
    centuries = {f"{century}00" for century in _centuries(source)}
    return centuries.union(*(pair[1:] for pair in _glued(source, english)))


def _replaced(source: Numbers, english: Numbers, language: str) -> bool:
    """A number is gone, and another one came. One with a unit such as feet can be a conversion."""
    lost = {number.digits for number in source.found if _lost(number, english, language)}
    return not lost <= _explained(source, english) and any(
        not _IMPERIAL.match(english.text, number.end) for number in new_numbers(source, english)
    )


def changed(source: Numbers, english: Numbers, language: str) -> bool:
    """Whether the English gives another number than the source, written in ``language`` (NLLB's code)."""
    return source.written != english.written and (
        bool(_glued(source, english))
        or _wrong_century(source, english)
        or _point_moved(source, english, language)
        or _replaced(source, english, language)
    )
