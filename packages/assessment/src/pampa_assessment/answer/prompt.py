"""Zero-shot prompt that asks the model for the habitats around a place.

The gold classes describe the area of the place's polygon on the EUNIS map,
not the sentence itself, so the prompt asks for the habitats around the place
and allows likely guesses. Each class line shows its full path in the EUNIS
tree. The map classes without a name get a short description, and ``NODATA``
is not offered.
"""

from __future__ import annotations

from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from pampa_assessment.legend import EunisClass, Legend

PROMPT_VERSION = "zero-shot-v2"

INSTRUCTIONS = (
    "You read one sentence about a place and name the EUNIS habitat classes of "
    "the area around that place. The sentence may be about a building, a business "
    "or an event: use any clue about the location (town or countryside, coast, "
    "mountains, forest, water, farmland) to infer the surrounding habitats. Most "
    "places have one to three classes. Name every class that is likely, even if "
    "the sentence does not state it. Use only identifiers from the list. Think "
    "briefly, in a few sentences, then end with one line: "
    "`FINAL: <identifiers separated by commas>`. Answer `FINAL: none` only if the "
    "sentence gives no clue at all about the place."
)

EXCLUDED = frozenset({"NODATA"})
DESCRIPTIONS = {
    "URBAN": "Built-up areas: towns, villages, industry, roads",
    "SEA": "Sea and marine waters",
    "WATER_COURSES": "Rivers, streams and canals",
    "LAKES_RESERVOIRS": "Lakes, ponds and reservoirs",
    "TRANSITIONAL_WATERS": "Estuaries and coastal lagoons",
}


def candidates(legend: Legend) -> list[EunisClass]:
    """Return the classes the model may answer: the finest ones, minus exclusions."""
    return [c for c in legend.finest_classes() if c.identifier not in EXCLUDED]


def label(item: EunisClass, legend: Legend) -> str:
    """Return the path of names from the broadest ancestor down to the class."""
    return " > ".join(_name(step) for step in legend.lineage(item))


def _name(item: EunisClass) -> str:
    return DESCRIPTIONS.get(item.identifier) or item.name or item.identifier


def candidate_block(legend: Legend) -> str:
    """Render the candidate classes as one identifier and path per line."""
    return "\n".join(f"- {item.identifier}: {label(item, legend)}" for item in candidates(legend))


WORLDCOVER_VERSION = "worldcover-zero-shot-v1"
WORLDCOVER_INSTRUCTIONS = (
    "You read one sentence about a place and name the ESA WorldCover land-cover "
    "classes of the area around that place. The sentence may be about a building, "
    "a business or an event: use any clue about the location (town or countryside, "
    "coast, mountains, forest, water, farmland) to infer the surrounding land cover. "
    "Most places have one to three classes. Name every class that is likely, even if "
    "the sentence does not state it. Use only identifiers from the list. Think "
    "briefly, in a few sentences, then end with one line: "
    "`FINAL: <identifiers separated by commas>`. Answer `FINAL: none` only if the "
    "sentence gives no clue at all about the place."
)
# Task -> (prompt version, system instructions, heading of the class list).
TASKS = {
    "eunis": (PROMPT_VERSION, INSTRUCTIONS, "Habitat classes"),
    "worldcover": (WORLDCOVER_VERSION, WORLDCOVER_INSTRUCTIONS, "Land-cover classes"),
}


def build_messages(sentence: str, legend: Legend, task: str = "eunis") -> list[dict[str, str]]:
    """Return the chat messages for one sentence, for the EUNIS or WorldCover task."""
    _, instructions, heading = TASKS[task]
    user = f"{heading}:\n{candidate_block(legend)}\n\nSentence:\n{sentence}"
    return [
        {"role": "system", "content": instructions},
        {"role": "user", "content": user},
    ]
