import pytest

from pampa_corpus.normalize.languages import UNDETERMINED, normalize


@pytest.mark.parametrize(
    ("scheme", "expected"),
    [
        ("glotlid", {"spa_Latn": "spa_Latn", "zxx_Zxxx": "zxx_Zxxx", "spa": UNDETERMINED}),
        ("iso639_3", {"fra": "fra_Latn", "ita": "ita_Latn", "rus": "rus_Cyrl", "arb": "arb_Arab"}),
        # The scripts GlotLID uses, where the usual one differs.
        (
            "iso639_3",
            {
                "cmn": "cmn_Hani",
                "gan": "gan_Hani",
                "jpn": "jpn_Jpan",
                "kor": "kor_Hang",
                "lzh": "lzh_Hani",
                "wuu": "wuu_Hani",
                "yue": "yue_Hani",
            },
        ),
        # An individual language takes the script of its macrolanguage.
        (
            "iso639_3",
            {"pbt": "pbt_Arab", "khk": "khk_Cyrl", "npi": "npi_Deva", "ydd": "ydd_Hebr", "ory": "ory_Orya"},
        ),
        # A macrolanguage becomes the individual language GlotLID has.
        (
            "iso639_3",
            {"ara": "arb_Arab", "aze": "azj_Latn", "msa": "zsm_Latn", "zho": "cmn_Hani", "est": "ekk_Latn"},
        ),
        ("iso639_3", {"01": UNDETERMINED, "not a code!": UNDETERMINED, "qaa": "qaa_Latn", "als": "als_Latn"}),
        (
            "wikimedia",
            {
                "fr": "fra_Latn",
                "ru": "rus_Cyrl",
                "ja": "jpn_Jpan",
                "ko": "kor_Hang",
                "sr": "srp_Cyrl",
                "ceb": "ceb_Latn",
                "not a code!": UNDETERMINED,
            },
        ),
        # Codes with a meaning of their own on Wikimedia.
        (
            "wikimedia",
            {
                "als": "gsw_Latn",
                "azb": "azb_Arab",
                "bat-smg": "sgs_Latn",
                "be-tarask": "bel_Cyrl",
                "bh": "bho_Deva",
                "cbk-zam": "cbk_Latn",
                "cdo": "cdo_Latn",
                "eml": "egl_Latn",
                "fiu-vro": "vro_Latn",
                "hak": "hak_Latn",
                "map-bms": "jav_Latn",
                "nan": "nan_Latn",
                "nds-nl": "nds_Latn",
                "nrm": "nrf_Latn",
                "roa-rup": "rup_Latn",
                "roa-tara": "nap_Latn",
                "sh": "hbs_Latn",
                "simple": "eng_Latn",
                "zh-classical": "lzh_Hani",
                "zh-min-nan": "nan_Latn",
                "zh-yue": "yue_Hani",
            },
        ),
        # Macrolanguages again.
        (
            "wikimedia",
            {
                "az": "azj_Latn",
                "ar": "arb_Arab",
                "et": "ekk_Latn",
                "fa": "fas_Arab",
                "ku": "kmr_Latn",
                "lv": "lvs_Latn",
                "mg": "plt_Latn",
                "mn": "khk_Cyrl",
                "ms": "zsm_Latn",
                "ne": "npi_Deva",
                "no": "nob_Latn",
                "or": "ory_Orya",
                "om": "gaz_Latn",
                "ps": "pbt_Arab",
                "qu": "quy_Latn",
                "sq": "als_Latn",
                "sw": "swh_Latn",
                "uz": "uzn_Latn",
                "yi": "ydd_Hebr",
                "zh": "cmn_Hani",
            },
        ),
    ],
)
def test_normalize(scheme, expected):
    assert {code: normalize(code, scheme) for code in expected} == expected


@pytest.mark.parametrize("code", [None, "", "und", "unknown"])
@pytest.mark.parametrize("scheme", ["glotlid", "iso639_3", "wikimedia"])
def test_undetermined(code, scheme):
    assert normalize(code, scheme) == UNDETERMINED
