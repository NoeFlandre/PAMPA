"""What one generation records: the row a labelling run writes for each distinct text."""

from dataclasses import dataclass
from typing import TypedDict

MAX_RECORDED_TOKEN_COUNT = 2_147_483_647
# finish_reason of a row decided by rule instead of by the model (a letterless text).
RULE_NO_LETTERS = "rule:no_letters"
INPUT_TOO_LONG = "input_too_long"  # finish_reason of a prompt that did not fit the context


@dataclass(frozen=True, slots=True)
class Generation:
    """One model answer for one text, with its token counts and finish reason."""

    text_sha256: str
    raw_output: str
    prompt_tokens: int
    generated_tokens: int
    finish_reason: str
    truncated: bool
    verify_steps: int | None
    accepted_drafts: int | None
    proposed_drafts: int | None
    latency_s: float | None


class AnswerMeta(TypedDict, total=False):
    """What SGLang says of one answer. The last three only come with speculative decoding."""

    finish_reason: object
    completion_tokens: int | None
    e2e_latency: float | None
    spec_verify_ct: int | None
    spec_num_correct_drafts: int | None
    spec_num_proposed_drafts: int | None


class Answer(TypedDict, total=False):
    """One completion, as SGLang returns it."""

    text: str
    meta_info: AnswerMeta


def _finish_kind(finish: object) -> str:
    """The finish type of SGLang's ``finish_reason``: a dict with ``type``, or a plain string."""
    if isinstance(finish, dict):
        return str(finish.get("type", "unknown"))
    return str(finish) if finish else "unknown"


def from_sglang(text_sha256: str, output: Answer, prompt_tokens: int) -> Generation:
    """Read one SGLang completion dict (``text`` + ``meta_info``)."""
    meta = output.get("meta_info", {})
    kind = _finish_kind(meta.get("finish_reason"))
    steps = meta.get("spec_verify_ct")
    latency = meta.get("e2e_latency")
    return Generation(
        text_sha256=text_sha256,
        raw_output=str(output.get("text", "")),
        prompt_tokens=prompt_tokens,
        generated_tokens=int(meta.get("completion_tokens") or 0),
        finish_reason=kind,
        truncated=kind == "length",
        verify_steps=int(steps) if steps else None,
        accepted_drafts=meta.get("spec_num_correct_drafts"),
        proposed_drafts=meta.get("spec_num_proposed_drafts"),
        latency_s=None if latency is None else float(latency),
    )


def rule_decided_no(text_sha256: str, prompt_tokens: int) -> Generation:
    """The row of a letterless text: a plain ``no`` that parses like a model answer."""
    return Generation(
        text_sha256=text_sha256,
        raw_output="</think>no",
        prompt_tokens=prompt_tokens,
        generated_tokens=0,
        finish_reason=RULE_NO_LETTERS,
        truncated=False,
        verify_steps=None,
        accepted_drafts=None,
        proposed_drafts=None,
        latency_s=None,
    )


def input_too_long_failure(
    text_sha256: str,
    input_tokens: int,
    context_limit: int,
    max_new_tokens: int | None = None,
) -> Generation:
    """Record a terminal failure when the prompt or the requested completion will not fit.

    The counts come from SGLang's rejection, which ``engine.context_length_overflow`` has already checked.
    """
    if max_new_tokens is None:
        failure = f"{input_tokens}{'>=' if input_tokens == context_limit else '>'}{context_limit}"
    else:
        failure = f"{input_tokens}+{max_new_tokens}>{context_limit}"
    return Generation(
        text_sha256=text_sha256,
        raw_output=f"luf_failure:input_too_long:{failure}",
        prompt_tokens=input_tokens,
        generated_tokens=0,
        finish_reason=INPUT_TOO_LONG,
        truncated=False,
        verify_steps=None,
        accepted_drafts=None,
        proposed_drafts=None,
        latency_s=None,
    )
