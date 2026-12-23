"""Entry point.

Usage:
    python main.py "C:/path/to/parent"   # use that folder
    python main.py                        # use the current folder if it has
                                          # root-level images or face_index.db
"""

from __future__ import annotations

import sys
from pathlib import Path

import flet as ft

import db
import indexer
from ui import FaceIndexerApp


def resolve_parent(argv: list[str]) -> tuple[Path | None, str | None]:
    """Return ``(parent_dir, error_message)``."""
    if len(argv) > 1 and argv[1].strip():
        candidate = Path(argv[1]).expanduser()
        if candidate.is_dir():
            return candidate.resolve(), None
        return None, f"Folder not found: {candidate}"

    cwd = Path.cwd()
    if db.db_path(cwd).is_file() or indexer.has_root_images(cwd):
        return cwd.resolve(), None
    return None, None


def main() -> None:
    parent, error = resolve_parent(sys.argv)

    def app(page: ft.Page) -> None:
        FaceIndexerApp(page, parent, error)

    ft.run(app)


if __name__ == "__main__":
    main()
