from pampa_corpus.translation_benchmark import prompts


class Tokenizer:
    """Renders a chat as ``<user>content|options</user>`` and counts one token per word."""

    def apply_chat_template(self, conversation, **options):
        extra = dict(options)
        # text, ending on the model's turn
        assert (extra.pop("tokenize"), extra.pop("add_generation_prompt")) == (False, True)
        [turn] = conversation
        assert turn["role"] == "user"
        return f"<user>{turn['content']}|{extra}</user>"

    def encode(self, text, *, add_special_tokens):
        return [len(word) for word in text.split()] + ([0] if add_special_tokens else [])


def test_generic_chat_sends_the_instruction_through_the_chat_template():
    made = prompts.prompt("generic_chat", Tokenizer(), "Bonjour", "fr")
    assert made.text == "<user>" + prompts.GENERIC + "Bonjour|{}</user>"
    assert not made.special_tokens
    assert made.stop == ()


def test_qwen_turns_thinking_off():
    assert "{'enable_thinking': False}" in prompts.prompt("qwen_nothink", Tokenizer(), "x", None).text


def test_translategemma_names_the_language_or_falls_back_to_the_plain_instruction():
    coded = prompts.prompt("translategemma", Tokenizer(), "Hallo", "de")
    content = [{"type": "text", "source_lang_code": "de", "target_lang_code": "en", "text": "Hallo"}]
    assert coded.text == f"<user>{content}|{{}}</user>"
    plain = prompts.prompt("translategemma", Tokenizer(), "Silav", None)
    assert (
        plain.text
        == "<bos><start_of_turn>user\n" + prompts.GENERIC + "Silav<end_of_turn>\n<start_of_turn>model\n"
    )


def test_plamo_uses_its_format_with_the_bos_and_stops():
    made = prompts.prompt("plamo3_translate", Tokenizer(), "こんにちは", "ja")
    assert "<|plamo:tag|>input<|plamo:msg|>こんにちは" in made.text
    assert made.special_tokens
    assert made.stop == prompts.PLAMO_STOP


def test_budget_is_three_times_the_source_tokens_at_least_32():
    assert prompts.budget(Tokenizer(), "a b") == 32
    assert prompts.budget(Tokenizer(), " ".join(["w"] * 20)) == 60


def test_clean_keeps_what_follows_the_last_reasoning_block():
    assert prompts.clean("thinking</think>  Hello ") == "Hello"
    assert prompts.clean("a<channel|>b<channel|> c") == "c"
    assert prompts.clean(" plain ") == "plain"


def test_a_prompt_hash_is_its_text_sha256():
    assert prompts.Prompt("abc").sha256 == "ba7816bf8f01cfea414140de5dae2223b00361a396177a9cb410ff61f20015ad"
