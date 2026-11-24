"""Small file helpers shared by training, Ratings and weight export."""

from __future__ import annotations

import os
from collections.abc import Callable
from pathlib import Path


def write_atomic(path, write: Callable[[Path], object]) -> None:
    """Call `write` on a temp file next to `path`, then rename it into place,
    so a reader polling the folder never sees a partial file."""
    path = Path(path)
    tmp = path.with_name(path.name + ".tmp")
    write(tmp)
    os.replace(tmp, path)
