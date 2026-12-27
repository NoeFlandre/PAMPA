"""The thumbnails, each at an address of its own, so that a browser downloads only those on its screen.

The address starts with ``/gradio_api``: on the Space, Gradio's front server sends only that to Python. It
holds the revision of the sample. So a page opened before a new sample misses a photo but never shows a wrong
one, and a browser can keep a thumbnail for good.
"""

from starlette.exceptions import HTTPException
from starlette.requests import Request
from starlette.responses import Response
from starlette.routing import Route

from photos_explorer.corpus import Corpus

FOLDER = "gradio_api/thumbs"
KEPT = {"Cache-Control": "public, max-age=31536000, immutable"}


def address(corpus: Corpus, row: int) -> str:
    """Where the page finds the thumbnail of the photo at ``row``."""
    return f"{FOLDER}/{corpus.manifest['revision']}/{row}"


def route(corpus: Corpus) -> Route:
    """What answers at every ``address`` of ``corpus``."""

    def thumb(request: Request) -> Response:
        row = request.path_params["row"]
        if request.path_params["revision"] != corpus.manifest["revision"] or row >= corpus.sampled:
            raise HTTPException(404)
        return Response(corpus.thumb(row), media_type="image/webp", headers=KEPT)

    return Route(f"/{FOLDER}/{{revision}}/{{row:int}}", thumb)
