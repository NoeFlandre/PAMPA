"""The pages a reader of PAMPA meets, and the files that their links can name.

A page comes from one of two places: this repository (its READMEs, the website's landing page and the
packages' documentation) or a Hugging Face repository (a dataset or Space card, and the README of each of its
folders). ``pampa_common.links`` opens their links, ``pampa_common.examples`` runs their examples.
"""

import re
import subprocess
from dataclasses import dataclass
from pathlib import Path
from urllib.parse import unquote, urldefrag

from huggingface_hub import HfApi

CODE = "https://github.com/NoeFlandre/PAMPA"
SITE = "https://noeflandre.github.io/PAMPA/"
HUB = "https://huggingface.co"

HUB_REPOS = (  # each repository and its type
    ("NoeFlandre/PAMPA-Corpus", "dataset"),
    ("NoeFlandre/PAMPA-Photos", "dataset"),
    ("NoeFlandre/PAMPA-Assessment", "dataset"),
    ("NoeFlandre/inat-landscape-filtering", "dataset"),
    ("NoeFlandre/osm-geofabrik-raw-pbf-extracts", "dataset"),
    ("NoeFlandre/PAMPA-Corpus-Explorer", "space"),
    ("NoeFlandre/PAMPA-Photos-Explorer", "space"),
)

# The Markdown a reader opens on GitHub or on the website. The card templates and the tests' cards are left
# out: they hold placeholders, and the cards themselves are read from the Hub.
_READ = re.compile(r"[^/]+\.md|docs/index\.html|figures/README\.md|packages/[^/]+/(?:README\.md|docs/.+\.md)")


@dataclass(frozen=True)
class Page:
    """One page: the address its relative links start from, and its source text (Markdown or HTML)."""

    url: str
    text: str


@dataclass(frozen=True)
class Source:
    """A repository a reader browses: its address, all of its files on ``main``, and its pages."""

    url: str
    files: frozenset[str]
    pages: tuple[Page, ...]

    def holds(self, link: str) -> bool | None:
        """Whether the file or folder of ``main`` that ``link`` names exists; None if it names none."""
        named = re.fullmatch(
            rf"{re.escape(self.url)}/(?:blob|raw|resolve|tree)/main(?:/([^?]*))?(?:\?.*)?",
            urldefrag(link).url,
        )
        if named is None:
            return None
        path = unquote(named[1] or "").strip("/")
        return path in self.files or _is_folder(path, self.files)


def _is_folder(path: str, files: frozenset[str]) -> bool:
    """Whether some of ``files`` are in the folder ``path``; the empty path is the root."""
    return not path or any(file.startswith(f"{path}/") for file in files)


def repository(root: Path) -> Source:
    """The PAMPA repository checked out at ``root``."""
    listed = subprocess.run(
        ["git", "ls-files", "-z"],  # noqa: S607
        cwd=root,
        check=True,
        capture_output=True,
        text=True,
    )
    files = [file for file in listed.stdout.split("\0") if file]
    pages = [
        Page(_address(file), (root / file).read_text(encoding="utf-8"))
        for file in files
        if _READ.fullmatch(file)
    ]
    return Source(CODE, frozenset(files), tuple(pages))


def _address(file: str) -> str:
    return SITE if file == "docs/index.html" else f"{CODE}/blob/main/{file}"


def hub(repo: str, kind: str) -> Source:
    """The Hub repository ``repo`` of type ``kind`` (``dataset`` or ``space``) as it is on ``main`` now."""
    api = HfApi()
    info = {"dataset": api.dataset_info, "space": api.space_info}[kind](repo)
    files = [file.rfilename for file in info.siblings or []]
    url = f"{HUB}/{kind}s/{repo}"

    def page(file: str) -> Page:
        path = api.hf_hub_download(repo, file, repo_type=kind, revision=info.sha)
        return Page(f"{url}/blob/main/{file}", Path(path).read_text(encoding="utf-8"))

    return Source(url, frozenset(files), tuple(page(file) for file in files if file.endswith(".md")))


def sources(root: Path) -> list[Source]:
    """Every source of pages: the repository at ``root``, then the Hub repositories."""
    return [repository(root), *(hub(repo, kind) for repo, kind in HUB_REPOS)]
