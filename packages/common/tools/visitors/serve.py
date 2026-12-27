"""An explorer on this machine, on real or test data, with a stand-in for the model that encodes the queries.

No GPU and no model are needed: a query becomes the vector of a row that its text picks, always the same.

Run it in the explorer's environment, from ``packages/<corpus or photos>/space``:

    uv run python ../../common/tools/visitors/serve.py EXPLORER_DATA --port 7861 --encoding 0.3
"""

import argparse
import os
import sys
import time
import zlib
from collections.abc import Callable
from importlib import import_module
from pathlib import Path

import numpy as np


def stand_in(rows: np.ndarray, seconds: float) -> Callable[[str], np.ndarray]:
    """An encoder that takes ``seconds``, as a GPU does, and returns one of ``rows``, at unit length."""

    def encode(query: str) -> np.ndarray:
        time.sleep(seconds)
        row = rows[zlib.crc32(query.encode()) % len(rows)].astype(np.float32)
        return row / np.linalg.norm(row)

    return encode


def main() -> None:
    """Serve the explorer of the current folder."""
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument("data", type=Path, help="a copy of the dataset's explorer/ folder")
    parser.add_argument("--port", type=int, default=7861)
    parser.add_argument("--encoding", type=float, default=0.3, help="seconds a query takes to encode")
    args = parser.parse_args()
    sys.path.insert(0, str(Path.cwd()))
    os.environ.update(GRADIO_SERVER_PORT=str(args.port), GRADIO_ANALYTICS_ENABLED="False")
    app = "corpus_explorer" if Path("corpus_explorer").is_dir() else "photos_explorer"
    ui, corpus = import_module(f"{app}.ui"), import_module(f"{app}.corpus").Corpus(args.data)
    index = corpus.index if isinstance(corpus.index, np.ndarray) else None
    rows = np.random.default_rng(0).normal(size=(64, corpus.index.d)) if index is None else index
    explorer = ui.Explorer(corpus, stand_in(rows, args.encoding), np.random.default_rng(0))
    ui.launch(ui.blocks(explorer), explorer)


if __name__ == "__main__":
    main()
