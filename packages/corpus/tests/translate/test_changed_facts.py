import pytest

from pampa_corpus.translate import facts


@pytest.mark.parametrize(
    ("source", "english", "language", "names"),
    [
        ("Fläche: 12,06 ha", "Area: 12.06 acres", "deu_Latn", ["unit_changed"]),
        ("Plaats (2 km)", "Village is 2 miles away", "nld_Latn", ["unit_changed"]),
        ("60 m² Terrasse", "A 200-square-foot terrace", "deu_Latn", ["unit_changed"]),
        ("Ang yuta 610 milimetro", "It rains 610 millimeters (23.6 miles)", "ceb_Latn", ["unit_changed"]),
        ("Eintritt 20 €", "Admission $20", "deu_Latn", ["unit_changed"]),
        ("Erbaut 1883–1940", "Built in 18831940", "deu_Latn", ["number_changed"]),
        ("Le lac est à l’est.", "The lake is to the west.", "fra_Latn", ["direction_changed"]),
        ("1883–1940, 2 ha à l’est", "18831940, 2 acres to the west", "fra_Latn", list(facts.NAMES)),
    ],
)
def test_a_changed_fact_is_named(source, english, language, names):
    assert facts.failed(source, english, language) == names


@pytest.mark.parametrize(
    ("source", "english", "language"),
    [
        ("40 m hoch", "40 metres (131 ft) high", "deu_Latn"),
        ("18 m, sechs Meter dick", "60 feet, 20 feet [6 m] thick", "deu_Latn"),
        ("12 km entfernt", "7.5 miles away", "deu_Latn"),
        ("13 Kolonien, 4 m hoch", "13 colonies, 13 ft (4 m) tall", "deu_Latn"),
        ("5 Meilen", "5 miles", "deu_Latn"),
        ("5 miles", "5 miles", "fra_Latn"),
        ("63feet", "63 feet", "jpn_Jpan"),
        ("30 cm", "30 inches", "deu_Latn"),
        ("0 km", "0 miles", "deu_Latn"),
        ("Im Dorf", "In the village, 12 miles", "deu_Latn"),
        ("Drei Häuser", "Three houses", "deu_Latn"),
        ("20 € / 22 $", "20 € / $22", "deu_Latn"),
        ("20 €", "20 euros", "deu_Latn"),
        ("Le lac est à l'est.", "The lake is to the east.", "fra_Latn"),
        ("À l’est et à l’ouest", "To the west", "fra_Latn"),
        ("À l’est", "West and east", "fra_Latn"),
        ("à l’est", "to the west", "cat_Latn"),
        ("Siehe https://a.de/1883-1940", "See https://a.de/18831940", "deu_Latn"),
    ],
)
def test_a_fact_that_stays_has_no_name(source, english, language):
    assert facts.failed(source, english, language) == []
