"""The page both explorers share: its libraries, map script, dark theme and style."""

from importlib.resources import files

import gradio as gr

ASSETS = files("explorer_base").joinpath("assets")
LIBRARIES = (
    '<link rel="stylesheet" href="https://unpkg.com/maplibre-gl@4.7.1/dist/maplibre-gl.css">'
    '<script src="https://unpkg.com/maplibre-gl@4.7.1/dist/maplibre-gl.js"></script>'
    '<script src="https://unpkg.com/h3-js@4.1.0/dist/h3-js.umd.js"></script>'
    '<script src="https://unpkg.com/deck.gl@9.0.38/dist.min.js"></script>'
)

THEME = gr.themes.Base(
    primary_hue="lime",
    neutral_hue="zinc",
    font=[gr.themes.GoogleFont("Inter"), "system-ui", "sans-serif"],
    font_mono=[gr.themes.GoogleFont("JetBrains Mono"), "monospace"],
).set(
    body_background_fill_dark="#0b0e14",
    block_background_fill_dark="#131821",
    background_fill_secondary_dark="#131821",
    border_color_primary_dark="#232a36",
    body_text_color_dark="#e6e8ee",
    body_text_color_subdued_dark="#8b93a4",
    button_primary_background_fill_dark="#9ccf6a",
    button_primary_text_color_dark="#0b0e14",
)


DARK = "() => document.body.classList.add('dark')"  # the explorers are dark whatever the system theme


def script(own: str) -> str:
    """The map's script: the shared one, then the app's ``own``, which starts it."""
    return ASSETS.joinpath("base.js").read_text() + own


def launch(demo: gr.Blocks, style: str) -> None:
    """Serve ``demo`` with the explorers' dark theme and style, then the app's own ``style``."""
    demo.launch(theme=THEME, css=ASSETS.joinpath("base.css").read_text() + style, js=DARK)
