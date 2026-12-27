"""Tell the text of a site's owner from the text of someone else at the same address.

An address that its owner gave up is often bought: it then shows a notice of sale, or a text about online
gambling in the language of the old site. A site can also show a wait page to a visitor that it takes for a
robot. None of them says anything about the place on the map.
"""

import re

GAMBLING = 3  # times that a text names it: fewer are often a visitor's comment, or a hotel with a casino
_NOTICE_WORDS = 150  # a longer page with the words of a notice is about something else
_GAMBLING = re.compile(
    r"online[- ]casino|casino online|casinos? en ligne|online slots?|slot gacor|judi online|gamstop"
    r"|1xbet|mostbet|free spins|freispiele|giri gratis|tours gratuits|no deposit bonus|casino bonus"
    r"|bonus sans dépôt|sportsbook|bookmaker|betting sites?|wagering|crazy time"
    r"|kasyn[ao]? (?:online|internetow)|онлайн[- ]казино|казино онлайн",
    re.IGNORECASE,
)
_SALE = re.compile(
    r"(?:domain|domain name) (?:is|may be) (?:available )?for (?:sale|purchase)|buy this domain"
    r"|domain name has been registered with|domain has expired|diese domain steht zum verkauf"
    r"|account has been suspended|account suspended",
    re.IGNORECASE,
)
_WAIT = re.compile(r"request is being verified|checking your browser", re.IGNORECASE)


def foreign(text: str) -> str | None:
    """Why ``text`` is not the owner's: ``visitor_check`` or ``squatted``. None when it can be."""
    if len(text.split()) <= _NOTICE_WORDS:
        if _WAIT.search(text):
            return "visitor_check"
        if _SALE.search(text):
            return "squatted"
    return "squatted" if len(_GAMBLING.findall(text)) >= GAMBLING else None
