# /// script
# requires-python = ">=3.11"
# dependencies = ["duckdb>=1.1"]
# ///
"""The captioning appendix of the PAMPA report: the caption prompt, then one photo with its two captions.

Writes appendix.tex, a LaTeX fragment for a document that defines the `promptbox` tcolorbox (title as its one
argument). The prompt is read from the photos package (PROMPT), so the appendix quotes the prompt the dataset
used. The two captions are read verbatim from PAMPA-Photos at the release of ../releases.csv, which the first
line of the fragment names. The photo is the one of the teaser (../teaser/photo.jpg), included as PHOTO.

Run:  uv run --script build.py [OUTPUT]   (default: appendix.tex next to this file)
"""

from __future__ import annotations

import csv
import sys
from pathlib import Path

HERE = Path(__file__).parent
PROMPT = HERE.parents[1] / "packages/photos/src/pampa_photos/caption/prompts/caption-v2.md"
with (HERE.parent / "releases.csv").open(encoding="utf-8") as file:
    [RELEASE] = [row for row in csv.DictReader(file) if row["dataset"] == "photos"]
PHOTO_ID = "05da6bea8a9e743a"  # wikimedia, the teaser photo
PHOTO = "assets/caption_example_photo.jpg"
CAPTIONERS = (("gemma4", "Gemma 4 E4B"), ("lfm3_vl", "LFM3-VL-2B"))

SOURCE = f"% Captions of PAMPA-Photos {RELEASE['tag']} ({RELEASE['revision']})"

ESCAPES = {
    "\\": r"\textbackslash{}",
    "&": r"\&",
    "%": r"\%",
    "$": r"\$",
    "#": r"\#",
    "_": r"\_",
    "{": r"\{",
    "}": r"\}",
    "~": r"\textasciitilde{}",
    "^": r"\textasciicircum{}",
    "<": r"\textless{}",
    ">": r"\textgreater{}",
}

INTRO = r"""\clearpage
\section{Captioning prompt}
\label{app:caption-prompt}
Both captioners (Gemma~4~E4B and LFM3-VL-2B) receive the prompt below with each photo
(version \texttt{caption-v2}). Each photo takes 280 visual tokens and each caption at most 1,024 new tokens.
Gemma samples with temperature 1.0, top-p 0.95, top-k 64 and a seed derived from the photo.
LFM samples with temperature 0.1, top-k 50 and repetition penalty 1.1, with thinking off.
Both follow the defaults of their model card.
The 311 LFM captions cut at 1,024 tokens were generated again with 2,048, and 18 of them with 4,096.
"""

FIGURE_CAPTION = (
    r"Both captions of one photo, in full and verbatim (the photo of Figure~\ref{fig:teaser}, taken "
    r"inside the Süderlügumer Binnendünen nature reserve, Germany). Captions from PAMPA Photos, "
    r"\texttt{captions/gemma4} and \texttt{captions/lfm3\_vl}. "
    r"Photo: Nightflyer, Wikimedia Commons, CC BY-SA 4.0."
)


def escape(text: str) -> str:
    """`text` as LaTeX: special characters escaped, straight double quotes as typographic ones."""
    out = "".join(ESCAPES.get(c, c) for c in text)
    while '"' in out:
        out = out.replace('"', "``", 1).replace('"', "''", 1)
    return out


def prompt_body(prompt: str) -> str:
    r"""The prompt as box content: a blank line becomes \smallskip, the lines of a block end with \\."""
    blocks = [block.splitlines() for block in prompt.strip().split("\n\n")]
    return "\n\n\\smallskip\n".join("\\\\\n".join(escape(line) for line in lines) for lines in blocks)


def box(title: str, body: str, size: str) -> str:
    """One promptbox with sans-serif, ragged-right text of LaTeX size `size`."""
    return f"\\begin{{promptbox}}{{{title}}}\n\\raggedright\\{size}\\sffamily\n{body}\n\\end{{promptbox}}"


def figure(captions: dict[str, str]) -> str:
    """The photo, then its captions side by side, one box per captioner, tops aligned."""
    columns = "\\hfill\n".join(
        f"\\begin{{minipage}}[t]{{0.49\\linewidth}}\\vspace{{0pt}}\n"
        f"{box(title, escape(captions[key]), 'scriptsize')}\n\\end{{minipage}}"
        for key, title in CAPTIONERS
    )
    return (
        "\\begin{figure}[h!]\n\\centering\n"
        f"\\includegraphics[width=0.62\\linewidth]{{{PHOTO}}}\n\n\\medskip\n{columns}\n"
        f"\\caption{{{FIGURE_CAPTION}}}\n\\label{{fig:caption-example}}\n\\end{{figure}}\n"
    )


def appendix(prompt: str, captions: dict[str, str]) -> str:
    """The whole fragment: the section, the prompt box and the example figure."""
    prompt_box = box("Captioning prompt", prompt_body(prompt), "footnotesize")
    return f"{SOURCE}\n{INTRO}\n{prompt_box}\n\n{figure(captions)}"


def read_captions() -> dict[str, str]:
    """The two captions of PHOTO_ID, read from the Hub at RELEASE (one query per captioner)."""
    import duckdb  # noqa: PLC0415  (only the build needs it, not the tests)

    root = f"hf://datasets/{RELEASE['repo']}@{RELEASE['revision']}/captions"
    captions = {}
    for key, _ in CAPTIONERS:
        query = f"SELECT caption FROM '{root}/{key}/wikimedia/*.parquet' WHERE photo_id = ?"  # noqa: S608 constants
        rows = duckdb.execute(query, [PHOTO_ID]).fetchall()
        if len(rows) != 1:
            raise SystemExit(f"{key}: expected one caption for {PHOTO_ID}, found {len(rows)}")
        captions[key] = rows[0][0]
    return captions


def main() -> None:
    """Write the fragment to the path given, or to appendix.tex next to this file."""
    output = Path(sys.argv[1]) if len(sys.argv) > 1 else HERE / "appendix.tex"
    output.write_text(appendix(PROMPT.read_text(encoding="utf-8"), read_captions()), encoding="utf-8")
    sys.stdout.write(f"{output}\n")


if __name__ == "__main__":
    main()
