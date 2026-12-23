"""Live Finder: scan a folder for photos of one person, without building an index.

Give one or more reference photos of the person (more angles = better recall).
Every photo in the folder is analyzed on the fly; a photo matches when one of its
*subject* faces (not a background person) is close to the references.

Results are not saved. Embeddings are cached in memory for the session so a
second scan of the same folder (for example with another threshold) is fast.
"""

from __future__ import annotations

import os
import threading
from dataclasses import dataclass
from pathlib import Path
from typing import Callable, Iterator

import numpy as np

import db
import faces as fe
import indexer

MODE_ALL = "all"  # alone or with others
MODE_SOLO = "solo"  # only photos where they are the only main subject
MODE_GROUP = "group"  # only photos where they are with other main subjects


class ReferenceFaceError(ValueError):
    """No usable face in the reference photo(s)."""


@dataclass
class Reference:
    path: Path
    embedding: np.ndarray
    thumbnail: bytes | None
    quality: float


@dataclass
class FinderMatch:
    path: Path
    distance: float
    similarity: float  # percent
    people: int  # main subjects in the photo, including the person
    thumbnail: bytes | None  # JPEG of the whole photo


@dataclass
class FinderSummary:
    scanned: int = 0
    matched: int = 0
    unreadable: int = 0
    stopped: bool = False


@dataclass
class _CachedPhoto:
    subjects: list[np.ndarray]  # embeddings of subject faces
    subject_count: int


_cache: dict[tuple[str, int, float], _CachedPhoto] = {}
_cache_lock = threading.Lock()
MAX_CACHE = 50_000


def load_reference(path: Path) -> Reference:
    """The main face of a reference photo (largest clear face)."""
    fe.warm_up()
    rgb, found = fe.analyze_path(Path(path))
    usable = [f for f in found if f.recognizable]
    if not usable:
        raise ReferenceFaceError(f"No clear face found in {Path(path).name}.")
    face = max(usable, key=lambda f: (f.eye_dist * (0.5 + f.quality)))
    return Reference(
        path=Path(path),
        embedding=face.embedding,
        thumbnail=indexer.safe_face_thumbnail(rgb, face.facial_area),
        quality=face.quality,
    )


def app_folders(root: Path) -> set[Path]:
    """Folders created by indexing ``root`` (person folders and 'together')."""
    root = Path(root).resolve()
    skip = {root / db.GROUPS_DIRNAME}
    if db.db_path(root).is_file():
        try:
            with db.FaceDB(root, read_only=True) as store:
                skip |= {root / c.folder_path for c in store.get_clusters().values()}
        except Exception:  # noqa: BLE001 - best effort
            pass
    for entry in root.iterdir() if root.is_dir() else []:
        if entry.is_dir() and db.PERSON_RE.match(entry.name):
            skip.add(entry)
    return {p.resolve() for p in skip}


def iter_images(root: Path, recursive: bool, skip_dirs: set[Path]) -> Iterator[Path]:
    root = Path(root)
    if not recursive:
        yield from indexer.list_root_images(root)
        return
    for dirpath, dirnames, filenames in os.walk(root):
        here = Path(dirpath)
        dirnames[:] = sorted(
            d for d in dirnames
            if not d.startswith(".") and (here / d).resolve() not in skip_dirs
        )
        for name in sorted(filenames, key=str.lower):
            p = here / name
            if indexer.is_image(p):
                yield p


def _photo_faces(path: Path) -> tuple[_CachedPhoto, object]:
    """Subject faces of a photo, from the session cache when unchanged.

    Returns ``(photo, rgb)``; ``rgb`` is None on a cache hit.
    """
    st = path.stat()
    key = (str(path.resolve()), st.st_size, st.st_mtime)
    with _cache_lock:
        cached = _cache.get(key)
    if cached is not None:
        return cached, None
    rgb, found = fe.analyze_path(path)
    subjects = [f for f in found if f.recognizable and f.subject]
    people = sum(1 for f in found if f.subject)  # includes companions turned away
    cached = _CachedPhoto(subjects=[f.embedding for f in subjects], subject_count=people)
    with _cache_lock:
        if len(_cache) >= MAX_CACHE:
            _cache.clear()
        _cache[key] = cached
    return cached, rgb


def find(
    root: Path,
    references: list[Reference],
    threshold: float,
    mode: str = MODE_ALL,
    recursive: bool = True,
    skip_app_folders: bool = True,
    on_match: Callable[[FinderMatch], None] | None = None,
    on_progress: Callable[[int, str], None] | None = None,
    stop_event: threading.Event | None = None,
) -> FinderSummary:
    """Scan ``root`` and report every photo of the reference person via ``on_match``."""
    if not references:
        raise ReferenceFaceError("Add at least one reference photo.")
    stop = stop_event or threading.Event()
    report = on_progress or (lambda *_: None)
    summary = FinderSummary()

    ref_index = indexer.EmbeddingIndex(
        np.zeros(len(references), dtype=np.int64), np.vstack([r.embedding for r in references])
    )
    skip = app_folders(root) if skip_app_folders else set()
    fe.warm_up()

    for path in iter_images(Path(root), recursive, skip):
        if stop.is_set():
            summary.stopped = True
            break
        summary.scanned += 1
        report(summary.scanned, f"Scanning {path.name}...")
        try:
            photo, rgb = _photo_faces(path)
        except Exception:  # noqa: BLE001 - unreadable or broken file: keep scanning
            summary.unreadable += 1
            continue
        if not photo.subjects:
            continue

        best = min(ref_index.cluster_distances(e)[0] for e in photo.subjects)
        if not indexer.is_match(best, threshold):
            continue
        people = photo.subject_count
        if mode == MODE_SOLO and people != 1:
            continue
        if mode == MODE_GROUP and people < 2:
            continue

        summary.matched += 1
        if on_match is not None:
            try:
                if rgb is None:
                    rgb = fe.load_image(path, max_side=600)
                thumb = indexer.photo_thumbnail(rgb)
            except Exception:  # noqa: BLE001
                thumb = None
            on_match(FinderMatch(path=path, distance=best,
                                 similarity=indexer.similarity_percent(best), people=people, thumbnail=thumb))
    return summary


def copy_matches(paths: list[Path], dest: Path) -> tuple[int, list[str]]:
    """Copy matched photos into ``dest`` without overwriting. Returns (copied, errors)."""
    copied, errors = 0, []
    for p in paths:
        try:
            indexer.safe_copy(Path(p), Path(dest))
            copied += 1
        except Exception as e:  # noqa: BLE001
            errors.append(f"{Path(p).name}: {e}")
    return copied, errors
