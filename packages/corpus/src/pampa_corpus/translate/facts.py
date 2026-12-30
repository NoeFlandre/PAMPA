"""Checks for a translation that reads well and says something else: another number, unit or direction.

The benchmark's checks (``checks``) look at the form of the output, and let these through. These look for the
few changes that a rule can find with few false alarms. The other errors stay unseen.
"""

import re
from collections.abc import Iterator

from pampa_corpus.translate.numbers import Number, Numbers, changed, new_numbers, plain

NAMES = ("number_changed", "unit_changed", "direction_changed")
_LINK = re.compile(r"(?i)(?:https?://|www\.)[^\s<>()\"]+|[\w.+-]+@[\w-]+(?:\.[\w-]+)+")
# The unit after a number of the English, and its size in the metric unit that it stands for.
_UNITS = (
    (r"feet|foot|ft", 0.3048),
    (r"miles?|mi", 1.609),
    (r"acres?", 0.4047),
    (r"inch(?:es)?", 2.54),
    (r"pounds?|lbs?", 0.4536),
    (r"sq(?:uare)?\.?[\s-]f(?:ee|oo)?t", 0.0929),
    (r"sq(?:uare)?\.?[\s-]mi(?:les?)?", 2.59),
)
_IMPERIAL = re.compile(r"(?i)[\s)-]*(?:" + "|".join(f"({names})" for names, _ in _UNITS) + r")\b")
# The place of the inch, from 1. Many languages have no word for it, and a copy of the number is right.
_INCH = 4
_POWERS = (1, 0.001, 0.01, 100, 1000)  # km for m, cm for m, and the reverse
_CLOSE = 0.1
# The same units in the source: words of the Latin, Cyrillic and Greek scripts, then of the others.
_SOURCE_IMPERIAL = re.compile(
    r"""(?ix)(?<![^\W\d_])(?:ft|feet|foot|mi|mil(?!i|l?en|lion|lon|joe|jun|jon)\w{0,6}|míl\w*|mijl\w*|meil\w*|mjil\w*|akr\w*|acr\w*|akre|pies?|pied\w*|fu[sß]s?\w*
    |fot|fod|voet|pés?|peus?|stóp|stopy?|ekar\w*|fut\w*|фут\w*|мил\w*|акр\w*|jalk\w*|láb\w*|picioare|morgen|μ[ιί]λ\w*|ποδι\w*|πόδι\w*|lbs?|pf\w+|pund\w*
    |piedi|miglia?|cuerd\w*|ayak|kaki|фт|стапк\w*|lliur\w*|libras?|livres?|funt\w*|fit|milia|batu|λ[ιί]βρ\w*|pon|troedfedd\w*|mejl\w*|bt)\b
    |["\u2033\u2032]|英[呎尺里畝亩]|[呎哩尺寸]|フィート|マイル|エーカー|에이커|피트|마일|فوت|فٹ|أكر|جریب|قدم|ميل|مایل|میل|فدان|אקר|רגל|מיל
    |एकड़|एकर|एकड|फ[ीु]ट|मील|मैल|একর|ফুট|মাইল|அடி|ஏக்க|ఎకర|అడుగ|మైళ్|మై|ಅಡಿ|ಮೈಲ|ಎಕರೆ|மைல்|සැතපුම්|අඩි|අක්කර|મા[ઈઇ]લ|ફૂટ|ਮੀਲ|ਏਕੜ|ਫੁੱਟ|ပေ|မိုင်|ဧက|മൈൽ|അടി|ഏക്ക|ฟุต|ไมล์|เอเคอร์|ფუტ|ոտն|մղոն|dặm|bộ"""
)
_EURO = re.compile(r"(?i)€|\beuros?\b")
_DOLLAR = re.compile(r"(?i)\$|\bdollars?\b")
_SOURCE_DOLLAR = re.compile(r"(?i)\$|dol|dól|дол|USD|ドル|美元|달러|دولار|डॉलर")
_FRENCH_EAST = re.compile(r"(?i)à l['\u2019]est\b")
_WEST = re.compile(r"(?i)ouest|west")
_ENGLISH_WEST = re.compile(r"(?i)\bwest")
_EAST = re.compile(r"(?i)east")


def _imperial(english: Numbers) -> Iterator[tuple[Number, int]]:
    """The numbers of the English with an imperial unit, and the place of this unit in ``_UNITS``, from 1."""
    for number in english.found:
        unit = _IMPERIAL.match(english.text, number.end)
        if unit and number.digits != "0":
            yield number, unit.lastindex or 0


def _doubtful(source: Numbers, english: Numbers) -> Iterator[tuple[Number, float]]:
    """Those that come from the source, and the size of their unit."""
    added = new_numbers(source, english)
    for number, place in _imperial(english):
        if number in added or (number.digits in source.digits and place != _INCH):
            yield number, _UNITS[place - 1][1]


def _converted(value: str, factor: float, metric: set[float]) -> bool:
    """Whether an imperial ``value`` is one of the ``metric`` ones of the source."""
    size = float(value) * factor
    return any(abs(size * power - known) <= _CLOSE * known + 0.06 for power in _POWERS for known in metric)


def _values(numbers: Numbers) -> set[float]:
    return {float(value) for number in numbers.found for value in number.values}


def _wrong_imperial(source: Numbers, english: Numbers) -> bool:
    """A number before an imperial unit that is the metric one as it was, or a wrong conversion."""
    # The English can also give the metric value: 20 feet (6 m) for six in letters.
    metric = _values(source) | _values(english)
    return bool(source.found) and any(
        not any(_converted(value, size, metric) for value in number.values)
        for number, size in _doubtful(source, english)
    )


def _unit(source: Numbers, english: Numbers) -> bool:
    """Metric units given as imperial ones without a right conversion, or euros given as dollars."""
    if _EURO.search(source.text) and _DOLLAR.search(english.text) and not _SOURCE_DOLLAR.search(source.text):
        return True
    return not _SOURCE_IMPERIAL.search(source.text) and _wrong_imperial(source, english)


def _direction(source: str, english: str, language: str) -> bool:
    """French "à l'est" (to the east) given as west, which NLLB does when the apostrophe is curly."""
    return (
        language == "fra_Latn"
        and bool(_FRENCH_EAST.search(source) and _ENGLISH_WEST.search(english))
        and not (_WEST.search(source) or _EAST.search(english))
    )


def failed(source: str, english: str, language: str) -> list[str]:
    """Names of the checks that a translation from ``language`` (NLLB's code) fails, in a fixed order."""
    before, after = (Numbers(plain(_LINK.sub(" ", text))) for text in (source, english))
    fails = (changed(before, after, language), _unit(before, after), _direction(source, english, language))
    return [name for name, failed in zip(NAMES, fails, strict=True) if failed]
