"""Tell the text of a site's owner from the text of someone else at the same address.

An address that its owner gave up is often bought: it then shows a notice of sale, or a text about online
gambling in any language. A site can also be broken into and show such a text beside its own. Or it shows a
wait page to a visitor that it takes for a robot. None of them says anything about the place on the map.

The expressions come from the web pages of v5.4, where 11,462 pages of this kind were found (#757). A real
hotel, school or casino rarely writes them: "casino" alone is not one of them.
"""

import re

import polars as pl

GAMBLING = 2  # different expressions that a text has: one alone is often a visitor's comment
SPAM = 3  # the same, for words that a real pharmacy or doctor writes more often
_SALE_WORDS = 350  # a longer page with the words of a notice is about something else
_HOST_WORDS = 250
_WAIT_WORDS = 150


def _any(*expressions: str) -> re.Pattern[str]:
    """One pattern for ``expressions``, in small letters as the text will be: faster than IGNORECASE."""
    return re.compile("|".join(expressions))


_GAMBLING = _any(
    # A game and the word "online", or "without", as in "casino without a licence"
    r"online[- ]?(?:casinos?|slots?|kasyn|kasino|gambling|betting|spielotheken?|poker|pokies)",
    r"(?:casinos?|slots?|poker|togel|judi|kasyn[aoy]?|cazinou(?:ri)?|kaszin[oó]k?|kasin[oa]?|казино"
    r"|рулетк[аи]|roulette) (?:online|en ligne|en línea|internetow|онлайн|en vivo|live|zonder|ohne|utan"
    r"|uden|uten|sans|sin|senza|non aams|not on)",
    r"онлайн[- ]?казино|live[- ](?:casino|dealer)|オンラインカジノ|온라인 ?카지노|카지노사이트",
    r"casinos? (?:bonus|bonuses|sites?|games?|utan|uden|ohne|zonder)",
    # What a player is offered
    r"free ?spins?|free ?spinów|freispiele|giri gratis|tours gratuits|tiradas gratis|darmowe spiny",
    r"фриспин|gratisspinn",
    r"(?:no|sin|sem|sans|senza|bez|ohne) (?:deposit bonus|depósito|dépôt|deposito|depozyt|einzahlung)",
    r"welcome bonus|bonus (?:de bienvenue|de bienvenida|benvenuto|powitaln|sem depósito)",
    r"willkommensbonus|välkomstbonus|deneme bonusu|wager(?:ing)? requirements?|omsättningskrav",
    # Machines and bets
    r"игровы[ехй]+ автомат|machines? à sous|tragamonedas|tragaperras|caça[- ]níqueis|spilleautomat",
    r"spelautomat|gokkast|sportsbook|sportwettenanbieter|paris sportifs|apuestas deportivas",
    r"scommesse sportive|apostas (?:esportivas|desportivas|online)|bukmacher|букмекерск",
    r"ставк[иа] на спорт|pariuri|canlı (?:casino|bahis)|bahis (?:siteleri|sitesi)|güncel giriş",  # noqa: RUF001
    # Indonesian, Vietnamese, Thai, Chinese and Korean
    r"slot[- ]?(?:gacor|deposit|resmi|terpercaya|terbaru|demo|thailand|qris|dana|\d{2,3}\b)",
    r"situs (?:slot|judi|toto|togel|resmi|bola|game)|bandar (?:slot|judi|togel|toto|bola)",
    r"link alternatif|live draw|\btogel\b|\bjudi\b|\bmaxwin|\bgacor\b|\brtp\b|toto (?:slot|macau|togel)",
    r"(?:data|keluaran) (?:hk|sgp|sdy)\b|nhà cái|cá cược|tài xỉu|nổ hũ|game bài|đổi thưởng|cổng game",
    r"สล็อต|บาคาร่า|เว็บตรง|คาสิโน|แทงบอล|หวยออนไลน์|娱乐城|百家乐|博彩|老虎机|棋牌|바카라|토토사이트|먹튀",
    # Names of games, their makers and their sites
    r"gates of olympus|sweet bonanza|book of (?:dead|ra)|starburst|crazy time|chicken road",
    r"aviator (?:game|игр|casino)|pragmatic play|\bnetent|microgaming|evolution gaming|play['’]?n go",  # noqa: RUF001
    r"hacksaw gaming|joker123|gamstop|cruks|oasis[- ]sperr|1xbet|\b1win\b|\b22bet|mostbet|melbet",
    r"parimatch|leovegas|sbobet|\bvavada|вавада|pin[- ]?up (?:casino|bet|az|kazino)",
)
_SPAM = _any(
    r"\bporno?\b|pornhub|xvideos|xnxx|\bmilfs?\b|call girls?|sexcam|sex ?chat|cam girls?|sex dolls?",
    r"blowjob|hookup (?:sites?|apps?)|adult dating|sex dating|escort (?:girls?|services?|agency)",
    r"sexkontakte|plan cul|sugar dadd|mail order bride|onlyfans|casual encounters|проститут|шлюх|эскорт",
    r"секс[- ]знаком|порно|成人视频|色情|phim sex|\bviagra|\bcialis\b|levitra|sildenafil|tadalafil|kamagra",
    r"vardenafil|canadian pharmacy|ed pills|potenzmittel|виагр|сиалис",
    r"steroids? (?:for sale|kaufen|online)|кокаин|мефедрон|гашиш|without (?:a )?prescription|ohne rezept",
    r"sans ordonnance|sin receta|senza ricetta|payday loans?|cash advance|bad credit|no credit check",
    r"instant loans?|микрозайм|займ онлайн|взять займ|essay writ\w+|write my (?:essay|paper)",
    r"paper writing service|custom essays?|homework help|купить диплом",
)
_SALE = _any(
    r"domain (?:name )?(?:is|may be|might be) (?:available )?for (?:sale|purchase)|domain for sale",
    r"want a domain name like|(?:buy|purchase|acquire|get|own) this domain",
    r"domain(?: name)? (?:has |is )?expired|renew it through your",
    r"domain (?:name )?(?:has been |is |is already )(?:now )?(?:successfully )?(?:registered|parked"
    r"|reserved|taken)",
    r"domain (?:name is managed by|parked|registered by|is pending renewal)",
    r"established domain ready to power|hugedomains|afternic|domainmarket|transaktionen überwacht",
    r"using our escrow service|brandable domains?|diese domain (?:ist|wird|steht|wurde|kaufen|könnte)",
    r"domain (?:steht )?zum verkauf",
    r"domaine (?:est à vendre|est réservé|a été (?:enregistré|réservé)|vient d|n['’]est pas|à vendre"  # noqa: RUF001
    r"|expiré)",
    r"domini?o (?:está |è )?(?:en venta|in vendita|registrado|già registrato|parcheggiato|expirado"
    r"|scaduto)",
    r"(?:este|questo) dominio|domínio (?:está |foi )?(?:à venda|registrado|expirado)",
    r"(?:dit domein|deze domeinnaam|domein(?:naam)?) (?:is |staat )?(?:te koop|geregistreerd"
    r"|gereserveerd|niet ingeschakeld)",
    r"kupić tę domenę|kupno domeny",
    r"domena (?:jest |została )?(?:na sprzedaż|zarejestrowana|zaparkowana|wygasła)",
    r"домен (?:продается|продаётся|продам|припаркован|не привязан|не прилинкован|зарегистрирован|истек)",
    r"купить домен|domén[ayeu] (?:je |byla |bola )?(?:na (?:prodej|predaj)|registrov|zatiaľ|parkov)",
    r"domain (?:név )?eladó|domænet|域名(?:出售|转让|已)|ドメインは お名前",
)
_HOST = _any(
    r"this account has been suspended|account suspended|site (?:is |has been )?suspended",
    r"site has been (?:disabled|deactivated)|nginx web server is successfully|web server's default page",
    r"default (?:welcome )?(?:web ?)?page (?:used|this|der|for)|plesk is a hosting|generated by plesk",
    r"index of /|proudly served by litespeed|web hosting - courtesy|no web ?site at this address",
    r"future home of something|no content has been uploaded|domain name has been bound",
    r"launch your business with wordpress|hosting (?:account )?(?:has )?expired|tariff expired",
    r"build your dream website fast|website not found|сайт не (?:установлен|опубликован|настроен)",
    r"сайт или его страница сейчас отключены",  # noqa: RUF001
)
_WAIT = _any(r"request is being verified|checking your browser")
_NOTICES = (
    (_WAIT, _WAIT_WORDS, "visitor_check"),
    (_SALE, _SALE_WORDS, "squatted"),
    (_HOST, _HOST_WORDS, "squatted"),
)
_START, _END = re.compile(r"\\b(?=[\w(])"), re.compile(r"\\b")  # of a word: what follows tells them apart


def _without_boundaries(pattern: str) -> str:
    """``pattern`` with any character but a small letter at each word boundary: it finds no less."""
    return _END.sub("(?:$|[^a-z])", _START.sub("(?:^|[^a-z])", pattern))


_LIKELY = "|".join(
    _without_boundaries(words.pattern) for words in (_GAMBLING, _SPAM, *(notice for notice, _, _ in _NOTICES))
)


def likely(text: pl.Expr) -> pl.Expr:
    """Whether ``foreign`` can have something to say of ``text``, which it is then worth asking.

    It reads the million web pages of a release in one minute, where ``foreign`` takes about 20. Word
    boundaries would make polars as slow.
    """
    return text.str.to_lowercase().str.contains(_LIKELY)


def foreign(text: str) -> str | None:
    """Why ``text`` is not the owner's: ``visitor_check`` or ``squatted``. None when it can be."""
    small, words = text.lower(), len(text.split())
    for notice, longest, reason in _NOTICES:
        if words <= longest and notice.search(small):
            return reason
    return "squatted" if _sells(small) else None


def _sells(text: str) -> bool:
    """Whether ``text`` is about online gambling, or about drugs, sex or loans."""
    return _different(_GAMBLING, text) >= GAMBLING or _different(_SPAM, text) >= SPAM


def _different(expressions: re.Pattern[str], text: str) -> int:
    """How many different ones of ``expressions`` ``text`` has."""
    return len(set(expressions.findall(text)))
