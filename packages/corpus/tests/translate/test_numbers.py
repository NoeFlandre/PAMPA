import pytest

from pampa_corpus.translate.numbers import Number, Numbers, changed, new_numbers, plain


def _changed(source, english, language="deu_Latn"):
    return changed(Numbers(plain(source)), Numbers(plain(english)), language)


@pytest.mark.parametrize(
    ("text", "values"),
    [
        ("007", {"7"}),
        ("1 234", {"1234"}),
        ("1'234", {"1234", "1.234"}),
        ("2,50", {"2.5"}),
        ("1.234", {"1234", "1.234"}),
        ("0.234", {"0.234"}),
        ("1234.567", {"1234.567"}),
        ("1.234.567", {"1234567"}),
        ("1.234,5", {"1234.5"}),
        ("1,234,567.89", {"1234567.89"}),
        ("12.05.2010", set()),
        ("1.234,567.8", set()),
        ("1.234.56", set()),
        ("1234.567.890", set()),
    ],
)
def test_a_number_is_worth_all_that_its_separators_can_mean(text, values):
    assert Number(text, len(text)).values == values


def test_numbers_are_read_in_the_digits_of_every_script_and_without_the_square_of_a_unit():
    assert [n.text for n in Numbers(plain("१२ km2, ٣٫٥ m², 1 234 567 et 1914 100")).found] == [
        "12",
        "3.5",
        "1 234 567",
        "1914",
        "100",
    ]


@pytest.mark.parametrize(
    ("source", "english", "language"),
    [
        ("Er lebte 1883–1940 hier.", "He lived here 18831940.", "deu_Latn"),
        ("Saison 2008/09", "Season 200809", "deu_Latn"),
        ("Fläche 13.164813 km²", "It has 13,164,813 square kilometres", "cym_Latn"),
        ("På 1700-tallet", "In the 17th century", "nob_Latn"),
        ("1800-luvulla", "In the 18th century", "fin_Latn"),
        ("Es hat 125 Einwohner.", "It has 340 inhabitants.", "deu_Latn"),
        ("Gebaut 1386", "Built in 2016", "deu_Latn"),
    ],
)
def test_another_number_is_found(source, english, language):
    assert _changed(source, english, language)


@pytest.mark.parametrize(
    ("source", "english", "language"),
    [
        ("Im Jahr 1990", "In 1990", "deu_Latn"),
        ("2,5 Hektar", "2.5 hectares", "deu_Latn"),
        ("1.250 Einwohner", "1,250 inhabitants", "deu_Latn"),
        ("Um 15:30 Uhr am 12.5.", "At 3:30 pm on 12 May", "deu_Latn"),
        ("Um 15.45 Uhr", "At 3.45 pm and 20 more", "deu_Latn"),
        ("Le XVI siècle, 12 rois", "The 16th century, twelve kings", "fra_Latn"),
        ("På 1700-tallet", "In the 18th century", "nob_Latn"),
        ("Fra 1700- til 1800-tallet", "From the 18th to the 19th century", "nob_Latn"),
        ("1600-tallet og 1700-tallet", "The 17th and the 18th century", "nob_Latn"),
        ("سال ۱۳۸۶", "In the year 2007", "pes_Arab"),
        ("ปี 2534", "In 1991", "tha_Thai"),
        ("平成 12 年", "In 2000", "jpn_Jpan"),
        ("民國 60 年", "In 1971", "zho_Hant"),
        ("3万人が住む 30", "30,000 people live there", "jpn_Jpan"),
        ("Sommer 1998", "Summer of 98 at 55 Street", "deu_Latn"),
        ("Sommer 98", "Summer of 1998", "deu_Latn"),
        ("Im Jahr 05", "In 2005", "deu_Latn"),
        ("12,3456 km", "12.35 kilometres", "deu_Latn"),
        ("Seit 80 Jahren", "For eighty years since 1066", "deu_Latn"),
        ("Es sind 40 m hoch", "It is 131 feet high", "deu_Latn"),
        ("Tel. 0341 125", "Phone", "deu_Latn"),
        ("5 Zimmer", "17 rooms", "deu_Latn"),
        ("20 Mio.", "20,000,000", "deu_Latn"),
        ("1914 und 45", "1914 and 1945", "deu_Latn"),
        ("Am 1.12.1990 und 45", "On 1 December 1990", "deu_Latn"),
        ("Heft 77, 1998", "Issue of 1998, page 9", "deu_Latn"),
        ("1.2345 万", "12345", "zho_Hans"),
        ("12.05.2010", "12052010", "deu_Latn"),
        ("Ore 9:30 e 12:30", "At 9.30 and 12.30", "ita_Latn"),
        ("4万5,360 立方メートル", "45,360 cubic metres", "jpn_Jpan"),
        ("18225 nafar", "18 , 225 people", "uzn_Latn"),
        ("av 21.9. 1989, er", "of 21.9.1989, it is", "nob_Latn"),
        ("1억 5,000만 개", "150 million", "kor_Hang"),
        ("4만 5,360 명", "45,360 people", "kor_Hang"),
        ("2万8千㎡", "28,000 m2", "jpn_Jpan"),
        ("20،000 لوگ", "20,000 people", "urd_Arab"),
        ("43.8232222222222", "43.82322222222", "deu_Latn"),
        ("Kurs 0,57 und 45", "Rate 0.57, 0.12", "deu_Latn"),
        ("Riedificato nell'800", "Rebuilt in the 1800s", "ita_Latn"),
        ("In de jaren zeventig van de 20e eeuw", "In the 1970s", "nld_Latn"),
    ],
)
def test_the_same_number_written_another_way_is_not_another_one(source, english, language):
    assert not _changed(source, english, language)


def test_a_number_that_the_source_explains_is_not_new():
    def new(source, english):
        return [n.text for n in new_numbers(Numbers(plain(source)), Numbers(plain(english)))]

    assert new("Haus 7", "House 7 and 9, 12") == ["12"]
    assert new("XVI, 98", "16, 1998, 1905") == ["1905"]
    assert new("1700-tallet", "17th, 18th, 19th") == ["19"]
    assert new("1883–1940", "18831940") == []
    assert new("2,50", "250 and 2500 and 5") == []
