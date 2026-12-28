import pytest

from pampa_corpus.translate import checks


@pytest.mark.parametrize(
    ("source_tokens", "budget"),
    [(0, 32), (5, 32), (10, 32), (11, 33), (40, 120), (682, 2046), (683, 2048), (10_000, 2048)],
)
def test_budget_is_three_times_the_source_clamped_to_32_and_2048(source_tokens, budget):
    assert checks.budget(source_tokens) == budget


def test_a_clean_translation_fails_no_check():
    assert checks.failed("Le chat dort.", "The cat sleeps.", "eng_Latn") == []


def test_an_empty_output_is_empty_and_too_short_but_not_in_a_wrong_language():
    assert checks.failed("Le chat dort.", "   ", "fra_Latn") == ["empty", "length_ratio_outlier"]


@pytest.mark.parametrize(
    "output",
    [
        "the the the the the",
        "I love it I love it I love it I love it",
        "a b c d e a b c d e a b c d e a b c d e",
    ],
)
def test_a_word_or_phrase_of_up_to_five_words_repeated_four_times_is_a_loop(output):
    assert "repetition_loop" in checks.failed(output, output + " x", "eng_Latn")


@pytest.mark.parametrize(
    "output",
    [
        "very very very good",
        "so very very very",
        "The museum opened in 1892 near the river.",
        "a b c d e f a b c d e f a b c d e f a b c d e f",
        "",
    ],
)
def test_three_repeats_or_a_period_over_five_words_is_not_a_loop(output):
    assert "repetition_loop" not in checks.failed(output, output, "eng_Latn")


def test_the_output_must_have_a_third_to_three_times_the_source_words():
    source = "one two three four five six seven eight nine ten"
    assert checks.failed(source, "a b c", "eng_Latn") == ["length_ratio_outlier"]
    assert checks.failed(source, "a b c d", "eng_Latn") == []
    assert checks.failed(source, " ".join(f"w{i}" for i in range(30)), "eng_Latn") == []
    assert checks.failed(source, " ".join(f"w{i}" for i in range(31)), "eng_Latn") == ["length_ratio_outlier"]


def test_the_lower_bound_is_0_33_not_a_third():
    source = " ".join(f"s{i}" for i in range(100))
    assert checks.failed(source, " ".join(f"w{i}" for i in range(33)), "eng_Latn") == []
    assert checks.failed(source, " ".join(f"w{i}" for i in range(32)), "eng_Latn") == ["length_ratio_outlier"]


def test_a_source_without_words_has_no_length_ratio():
    assert checks.failed("!!!", "anything at all", "eng_Latn") == []


def test_a_copy_ignores_case_punctuation_and_compatibility_forms():
    assert checks.failed("Paris, France.", "paris france", "eng_Latn") == ["untranslated_copy"]
    full_width_hello = "\uff28\uff45\uff4c\uff4c\uff4f"
    assert checks.failed(f"{full_width_hello}, World!", "hello world", "eng_Latn") == ["untranslated_copy"]
    assert checks.failed("Paris, France.", "Paris is in France.", "eng_Latn") == []
    assert checks.failed("!!!", "!!!", "eng_Latn") == []


def test_a_non_empty_output_identified_as_another_language_is_in_a_wrong_language():
    assert checks.failed("Bonjour le monde", "Hello the world", "fra_Latn") == ["wrong_language"]
