"""Incremental clustering into person folders, multi-face search, tagging, and
file operations. Face detection/embedding lives in ``faces.py``.

No UI code lives here. Functions are blocking; the UI runs them on worker threads.

Rules that keep different people out of each other's folders:
- A face is compared to a person using the average of (a) the distance to the
  person's centroid and (b) the mean distance to the person's 3 closest prints.
  A single stray print can no longer pull other people in (no "chaining").
- A match must also beat the second-best person by MATCH_MARGIN. If two people
  are about equally close, the face is left unsorted instead of guessed.
- Only clear faces ("core": large, sharp, frontal enough) are stored as prints
  that other photos are matched against, and only they can start a new person.
- Faces in one photo are assigned to different people, closest pairs first.
- Background people (much smaller or blurrier than the main faces) are ignored.
"""

from __future__ import annotations

import io
import os
import re
import shutil
import subprocess
import sys
import threading
from dataclasses import dataclass, field
from pathlib import Path
from typing import Callable

import numpy as np
from PIL import Image

import db
import faces as fe
from faces import ImageLoadError  # re-exported for the UI

IMAGE_EXTENSIONS = {".jpg", ".jpeg", ".png", ".webp", ".bmp"}
THUMB_SIZE = 112
MAX_TAG_LENGTH = 60
MATCH_MARGIN = 0.06  # best person must beat the runner-up by this much
TOP_K = 3
# Hard floor on top of the threshold slider: a match must be MORE than this
# similar (similarity % = (1 - distance) * 100). Weaker matches are skipped.
MIN_SIMILARITY = 45.0
MAX_MATCH_DISTANCE = 1.0 - MIN_SIMILARITY / 100.0


def similarity_percent(distance: float) -> float:
    return max(0.0, (1.0 - distance) * 100.0)


def is_match(distance: float, threshold: float) -> bool:
    """Within the user's threshold AND above the minimum similarity."""
    return distance <= threshold and distance < MAX_MATCH_DISTANCE

ProgressCallback = Callable[[int, int, str], None]  # (current, total, message)


class TagError(ValueError):
    """A person name cannot be used as a folder name."""


class IndexVersionError(RuntimeError):
    """The folder was indexed by an older, incompatible face pipeline."""


@dataclass
class IndexSummary:
    total: int = 0
    skipped: int = 0  # already processed in an earlier run
    indexed_images: int = 0
    faces_added: int = 0
    new_people: int = 0
    group_photos: int = 0
    ignored_faces: int = 0  # background people
    unclear_faces: int = 0  # too small/blurry/turned to identify reliably
    uncertain_faces: int = 0  # close to two people: not guessed
    stopped: bool = False
    no_faces: list[str] = field(default_factory=list)
    errors: list[str] = field(default_factory=list)  # "name: reason"


@dataclass
class FaceSearchResult:
    face_number: int
    thumbnail_png: bytes | None
    matched: bool
    cluster_id: int | None = None
    folder_name: str | None = None
    auto_name: str | None = None
    folder_path: str | None = None  # absolute
    similarity: float | None = None  # percent, (1 - distance) * 100
    distance: float | None = None
    note: str | None = None  # why it did not match, when useful


# --------------------------------------------------------------------------
# Matching
# --------------------------------------------------------------------------
def _l2(v: np.ndarray) -> np.ndarray:
    n = float(np.linalg.norm(v))
    return v / n if n > 0 else v


class EmbeddingIndex:
    """Core face prints in memory, grouped by person."""

    def __init__(self, cluster_ids: np.ndarray, matrix: np.ndarray) -> None:
        self._prints: dict[int, list[np.ndarray]] = {}
        self._cache: dict[int, tuple[np.ndarray, np.ndarray]] = {}
        for cid, row in zip(map(int, cluster_ids), matrix if len(cluster_ids) else []):
            self.add(cid, row)

    def __len__(self) -> int:
        return sum(len(v) for v in self._prints.values())

    def add(self, cluster_id: int, vec: np.ndarray) -> None:
        self._prints.setdefault(int(cluster_id), []).append(np.asarray(vec, dtype=np.float32))
        self._cache.pop(int(cluster_id), None)

    def _stack(self, cid: int) -> tuple[np.ndarray, np.ndarray]:
        if cid not in self._cache:
            m = np.vstack(self._prints[cid])
            self._cache[cid] = (m, _l2(m.sum(axis=0)))
        return self._cache[cid]

    def cluster_distances(self, vec: np.ndarray) -> dict[int, float]:
        """Robust distance from ``vec`` to every person."""
        out = {}
        for cid in self._prints:
            m, centroid = self._stack(cid)
            if m.shape[1] != vec.shape[0]:
                raise IndexVersionError("Embedding size in the index does not match the model.")
            d = np.sort(1.0 - m @ vec)
            d_topk = float(d[: min(TOP_K, len(d))].mean())
            d_centroid = 1.0 - float(centroid @ vec)
            out[cid] = 0.5 * (d_topk + d_centroid)
        return out


@dataclass
class Assignment:
    cluster_id: int | None
    distance: float | None
    ambiguous: bool = False
    runner_up: int | None = None


def assign_faces(face_list: list[fe.Face], index: EmbeddingIndex, threshold: float) -> list[Assignment]:
    """Match each face to a distinct person, closest pairs first, with a margin check."""
    dists = [index.cluster_distances(f.embedding) for f in face_list]
    candidates = sorted(
        (d, fi, cid) for fi, dd in enumerate(dists) for cid, d in dd.items() if is_match(d, threshold)
    )
    result = [Assignment(None, None) for _ in face_list]
    used_faces: set[int] = set()
    used_clusters: set[int] = set()
    for d, fi, cid in candidates:
        if fi in used_faces or cid in used_clusters:
            continue
        others = sorted(v for c, v in dists[fi].items() if c != cid)
        if others and others[0] - d < MATCH_MARGIN:
            runner = min((c for c in dists[fi] if c != cid), key=lambda c: dists[fi][c])
            result[fi] = Assignment(None, d, ambiguous=True, runner_up=runner)
            used_faces.add(fi)
            continue
        result[fi] = Assignment(cid, d)
        used_faces.add(fi)
        used_clusters.add(cid)
    return result


# --------------------------------------------------------------------------
# Files
# --------------------------------------------------------------------------
def is_image(path: Path) -> bool:
    return path.suffix.lower() in IMAGE_EXTENSIONS


def list_root_images(parent: Path) -> list[Path]:
    """Image files directly inside ``parent`` (never inside sub-folders)."""
    parent = Path(parent)
    if not parent.is_dir():
        return []
    return sorted(
        (p for p in parent.iterdir() if p.is_file() and is_image(p)),
        key=lambda p: p.name.lower(),
    )


def has_root_images(parent: Path) -> bool:
    return bool(list_root_images(parent))


def _unique_destination(folder: Path, name: str) -> Path:
    dest = folder / name
    stem, suffix = dest.stem, dest.suffix
    n = 1
    while dest.exists():
        dest = folder / f"{stem}_{n}{suffix}"
        n += 1
    return dest


def safe_copy(src: Path, folder: Path) -> Path:
    """Copy without overwriting. Verifies the size before returning."""
    folder.mkdir(parents=True, exist_ok=True)
    dest = _unique_destination(folder, src.name)
    # Exclusive create guards against a race with another process taking the name.
    with open(src, "rb") as fsrc, open(dest, "xb") as fdst:
        shutil.copyfileobj(fsrc, fdst, length=1024 * 1024)
    shutil.copystat(src, dest)
    if dest.stat().st_size != src.stat().st_size:
        dest.unlink(missing_ok=True)
        raise OSError(f"Copy of {src.name} to {folder.name} is incomplete")
    return dest


_safe_copy = safe_copy  # internal alias (tests patch this)


def open_path(path: str | Path) -> None:
    """Open a folder or file with the OS default handler."""
    path = str(path)
    if sys.platform.startswith("win"):
        os.startfile(path)  # type: ignore[attr-defined]
    elif sys.platform == "darwin":
        subprocess.Popen(["open", path])
    else:
        subprocess.Popen(["xdg-open", path])


open_folder = open_path


def preview_png(path: Path, max_side: int = 900) -> bytes:
    """Downscaled, EXIF-rotated PNG of an image for on-screen preview."""
    rgb = fe.load_image(Path(path), max_side=max_side)
    buf = io.BytesIO()
    rgb.save(buf, format="PNG")
    return buf.getvalue()


def photo_thumbnail(rgb: Image.Image, max_side: int = 260) -> bytes:
    im = rgb.copy()
    im.thumbnail((max_side, max_side))
    buf = io.BytesIO()
    im.save(buf, format="JPEG", quality=82)
    return buf.getvalue()


def face_thumbnail(rgb: Image.Image, area: dict, size: int = THUMB_SIZE) -> bytes:
    """Square PNG crop around ``facial_area`` with some padding."""
    x, y, w, h = (int(area.get(k, 0)) for k in ("x", "y", "w", "h"))
    side = int(max(w, h) * 1.3)
    cx, cy = x + w // 2, y + h // 2
    left = max(0, cx - side // 2)
    top = max(0, cy - side // 2)
    right = min(rgb.width, left + side)
    bottom = min(rgb.height, top + side)
    crop = rgb.crop((left, top, right, bottom))
    crop.thumbnail((size, size))
    buf = io.BytesIO()
    crop.save(buf, format="PNG")
    return buf.getvalue()


def safe_face_thumbnail(rgb: Image.Image, area: dict) -> bytes | None:
    try:
        return face_thumbnail(rgb, area)
    except Exception:  # noqa: BLE001 - thumbnails are cosmetic
        return None


# --------------------------------------------------------------------------
# Index version
# --------------------------------------------------------------------------
def _check_version(store: db.FaceDB, writable: bool) -> None:
    version = store.get_meta("pipeline")
    if version == fe.PIPELINE_VERSION:
        return
    if store.face_print_count() == 0:
        if writable:
            store.set_meta("pipeline", fe.PIPELINE_VERSION)
            store.commit()
        return
    raise IndexVersionError(
        "This folder was indexed with an older, less accurate face engine. "
        "To re-index: move the photos back into the main folder, delete the person "
        "folders, the 'together' folder and face_index.db, then start indexing again."
    )


# --------------------------------------------------------------------------
# Group ("together") folders
# --------------------------------------------------------------------------
def _group_folder_name(members: list[db.Cluster]) -> str:
    names = [c.folder_name for c in sorted(members, key=lambda c: c.auto_index)]
    name = " + ".join(names)
    if len(name) > 120:
        shown = names[:3]
        name = " + ".join(shown) + f" + {len(names) - len(shown)} more"
    return name


def _unique_group_path(parent: Path, base: str, taken: set[str]) -> str:
    rel = f"{db.GROUPS_DIRNAME}/{base}"
    n = 2
    while rel.lower() in taken or (parent / rel).exists():
        rel = f"{db.GROUPS_DIRNAME}/{base} ({n})"
        n += 1
    return rel


# --------------------------------------------------------------------------
# Tab 1: incremental indexing
# --------------------------------------------------------------------------
def run_indexing(
    parent: Path,
    threshold: float,
    move_files: bool,
    on_progress: ProgressCallback | None = None,
    stop_event: threading.Event | None = None,
) -> IndexSummary:
    """Sort new root-level photos of ``parent`` into person folders.

    ``stop_event`` is checked before each photo; the photo in progress always
    finishes (or rolls back) so the folders and DB stay consistent.
    """
    parent = Path(parent).resolve()
    report = on_progress or (lambda *_: None)
    stop = stop_event or threading.Event()
    summary = IndexSummary()

    images = list_root_images(parent)
    summary.total = len(images)
    if not images:
        report(0, 0, "No images found in the root of the Parent Directory.")
        return summary

    report(0, len(images), "Loading face models (first run downloads them)...")
    fe.warm_up()

    with db.FaceDB(parent) as store:
        _check_version(store, writable=True)
        clusters = store.get_clusters()
        groups = store.get_groups()
        index = EmbeddingIndex(*store.load_embeddings())

        for i, src in enumerate(images, start=1):
            if stop.is_set():
                summary.stopped = True
                report(i - 1, len(images), "Stopped.")
                break
            report(i, len(images), f"Processing {src.name}...")
            try:
                st = src.stat()
            except OSError as e:
                summary.errors.append(f"{src.name}: {e}")
                continue
            rel = src.name
            if store.is_processed(rel, st.st_size, st.st_mtime):
                summary.skipped += 1
                continue

            try:
                rgb, found = fe.analyze_path(src)
            except ImageLoadError as e:
                summary.errors.append(f"{src.name}: unreadable image ({e})")
                store.mark_processed(rel, st.st_size, st.st_mtime, db.STATUS_ERROR)
                store.commit()
                continue
            except Exception as e:  # noqa: BLE001 - keep the worker alive
                summary.errors.append(f"{src.name}: {type(e).__name__}: {e}")
                continue

            subjects = [f for f in found if f.recognizable and f.subject]
            summary.ignored_faces += sum(1 for f in found if f.recognizable and not f.subject)
            summary.unclear_faces += sum(1 for f in found if not f.recognizable)

            pending: _PendingImage | None = None
            try:
                pending = _index_one_image(
                    store, parent, src, rgb, subjects, index, clusters, groups, threshold
                )
                summary.uncertain_faces += pending.uncertain
                summary.unclear_faces += pending.unclear
                status = db.STATUS_INDEXED if pending.faces else db.STATUS_NO_FACES
                store.mark_processed(rel, st.st_size, st.st_mtime, status)
                store.commit()
            except Exception as e:  # noqa: BLE001
                store.rollback()
                if pending is not None:  # failed after the files were copied
                    pending.undo()
                summary.errors.append(f"{src.name}: {type(e).__name__}: {e}")
                continue

            if not pending.faces:
                summary.no_faces.append(src.name)
                continue
            pending.apply(index)

            summary.indexed_images += 1
            summary.faces_added += pending.faces
            summary.new_people += pending.new_people
            summary.group_photos += int(pending.is_group)

            if move_files:
                try:
                    src.unlink()
                except OSError as e:
                    summary.errors.append(f"{src.name}: copied, but could not delete original ({e})")
        else:
            report(len(images), len(images), "Done.")

    return summary


class _PendingImage:
    """File and in-memory changes for one photo, applied only after the DB commit."""

    def __init__(self, clusters: dict[int, db.Cluster], groups: dict[str, db.Group]) -> None:
        self._clusters = clusters
        self._groups = groups
        self.assignments: list[tuple[fe.Face, db.Cluster, bool]] = []  # face, person, use as print
        self.new_clusters: list[db.Cluster] = []
        self.new_group_key: str | None = None
        self.copies: list[Path] = []
        self.created_dirs: list[Path] = []
        self.is_group = False
        self.uncertain = 0
        self.unclear = 0

    @property
    def faces(self) -> int:
        return len(self.assignments)

    @property
    def new_people(self) -> int:
        return len(self.new_clusters)

    def apply(self, index: EmbeddingIndex) -> None:
        for face, cluster, is_core in self.assignments:
            if is_core:
                index.add(cluster.id, face.embedding)

    def undo(self) -> None:
        for cluster in self.new_clusters:
            self._clusters.pop(cluster.id, None)
        if self.new_group_key:
            self._groups.pop(self.new_group_key, None)
        for path in self.copies:
            path.unlink(missing_ok=True)
        for folder in reversed(self.created_dirs):
            try:
                folder.rmdir()
            except OSError:
                pass


def _index_one_image(
    store: db.FaceDB,
    parent: Path,
    src: Path,
    rgb: Image.Image,
    subjects: list[fe.Face],
    index: EmbeddingIndex,
    clusters: dict[int, db.Cluster],
    groups: dict[str, db.Group],
    threshold: float,
) -> _PendingImage:
    """Assign subject faces, copy the photo to each person's folder (and the group
    folder when 2+ people are in it), and write face prints. Does not commit.

    On failure, file copies and new folders are removed before re-raising; the
    caller rolls back the DB transaction.
    """
    pending = _PendingImage(clusters, groups)
    try:
        # Matched against the index as it was before this photo, so two people in
        # one picture never merge with each other.
        for face, a in zip(subjects, assign_faces(subjects, index, threshold)):
            if a.ambiguous:
                pending.uncertain += 1
                continue
            if a.cluster_id is not None:
                # Only clear faces that are well inside the threshold become prints.
                use_as_print = face.core and a.distance <= threshold * 0.9
                pending.assignments.append((face, clusters[a.cluster_id], use_as_print))
            elif face.core:
                cluster = store.create_cluster(thumbnail=safe_face_thumbnail(rgb, face.facial_area))
                pending.new_clusters.append(cluster)
                clusters[cluster.id] = cluster
                pending.assignments.append((face, cluster, True))
            else:
                pending.unclear += 1  # unmatched and not clear enough to start a person

        person_copy: dict[int, Path] = {}
        for _, cluster, _ in pending.assignments:
            folder = parent / cluster.folder_path
            if not folder.exists():
                folder.mkdir(parents=True)
                pending.created_dirs.append(folder)
            dest = _safe_copy(src, folder)
            pending.copies.append(dest)
            person_copy[cluster.id] = dest

        members = [c for _, c, _ in pending.assignments]
        if len(members) >= 2:
            pending.is_group = True
            key = db.member_key(c.id for c in members)
            group = groups.get(key)
            if group is None:
                taken = {g.folder_path.lower() for g in groups.values()}
                rel = _unique_group_path(parent, _group_folder_name(members), taken)
                group = store.create_group(key, rel)
                groups[key] = group
                pending.new_group_key = key
            root = parent / db.GROUPS_DIRNAME
            if not root.exists():
                root.mkdir()
                pending.created_dirs.append(root)
            folder = parent / group.folder_path
            if not folder.exists():
                folder.mkdir(parents=True)
                pending.created_dirs.append(folder)
            pending.copies.append(_safe_copy(src, folder))

        for face, cluster, is_core in pending.assignments:
            store.add_face_print(
                cluster.id, db.to_rel(parent, person_copy[cluster.id]), face.embedding,
                is_core=is_core, quality=face.quality,
            )
    except Exception:
        pending.undo()
        raise
    return pending


# --------------------------------------------------------------------------
# People: list and tag (rename)
# --------------------------------------------------------------------------
_INVALID_CHARS = re.compile(r'[<>:"/\\|?*\x00-\x1f]')
_RESERVED = {"con", "prn", "aux", "nul", *(f"com{i}" for i in range(1, 10)),
             *(f"lpt{i}" for i in range(1, 10))}


def validate_tag(name: str) -> str:
    """Return a cleaned folder name or raise ``TagError``."""
    name = " ".join(name.split())
    if not name:
        raise TagError("Name cannot be empty.")
    if len(name) > MAX_TAG_LENGTH:
        raise TagError(f"Name is longer than {MAX_TAG_LENGTH} characters.")
    if _INVALID_CHARS.search(name):
        raise TagError('Name cannot contain < > : " / \\ | ? *')
    if name.endswith(".") or name in {".", ".."}:
        raise TagError("Name cannot end with a dot.")
    if name.split(".")[0].lower() in _RESERVED:
        raise TagError(f"'{name}' is reserved by Windows.")
    if name.lower() in {db.GROUPS_DIRNAME, db.DB_FILENAME.lower()}:
        raise TagError(f"'{name}' is used by the app.")
    if "+" in name:
        raise TagError("Name cannot contain '+' (used for group folders).")
    return name


def list_people(parent: Path) -> list[db.PersonInfo]:
    if not db.db_path(parent).is_file():
        return []
    with db.FaceDB(parent, read_only=True) as store:
        return store.list_people()


def tag_person(parent: Path, cluster_id: int, new_name: str) -> tuple[db.Cluster, list[str]]:
    """Rename a person's folder to ``new_name`` (empty = back to the generated name).

    Also renames the group folders this person belongs to. Returns the updated
    cluster and a list of non-fatal warnings. Must not run during indexing.
    """
    parent = Path(parent).resolve()
    warnings: list[str] = []
    with db.FaceDB(parent) as store:
        clusters = store.get_clusters()
        cluster = clusters.get(cluster_id)
        if cluster is None:
            raise TagError("This person no longer exists in the index.")

        name = cluster.auto_name if not new_name.strip() else validate_tag(new_name)
        if name == cluster.folder_name:
            return cluster, warnings
        if db.PERSON_RE.match(name) and name.lower() != cluster.auto_name.lower():
            raise TagError("Names like 'person_N' are reserved for generated folders.")
        for other in clusters.values():
            if other.id != cluster.id and name.lower() in {
                other.folder_name.lower(), other.auto_name.lower()
            }:
                raise TagError(f"Another person already uses '{name}'.")

        old_dir = parent / cluster.folder_path
        new_dir = parent / name
        same_dir = name.lower() == cluster.folder_name.lower()  # case-only change
        if new_dir.exists() and not same_dir:
            raise TagError(f"A folder named '{name}' already exists here.")

        renamed = False
        if old_dir.exists():
            os.rename(old_dir, new_dir)
            renamed = True
        try:
            store.set_cluster_folder(cluster.id, name, name)
            store.commit()
        except Exception:
            store.rollback()
            if renamed:
                os.rename(new_dir, old_dir)
            raise
        updated = db.Cluster(cluster.id, name, name, cluster.auto_name)
        clusters[cluster.id] = updated

        # Rename group folders that include this person.
        groups = store.get_groups()
        taken = {g.folder_path.lower() for g in groups.values()}
        for group in groups.values():
            if cluster.id not in group.member_ids:
                continue
            members = [clusters[m] for m in group.member_ids if m in clusters]
            taken.discard(group.folder_path.lower())
            new_rel = _unique_group_path(parent, _group_folder_name(members), taken)
            taken.add(new_rel.lower())
            old_path, new_path = parent / group.folder_path, parent / new_rel
            try:
                if old_path.exists():
                    os.rename(old_path, new_path)
                store.set_group_folder(group.id, new_rel)
                store.commit()
            except Exception as e:  # noqa: BLE001
                store.rollback()
                taken.discard(new_rel.lower())
                taken.add(group.folder_path.lower())
                warnings.append(f"Could not rename group folder '{group.folder_path}': {e}")
        return updated, warnings


# --------------------------------------------------------------------------
# Tab 2: multi-face search against the index
# --------------------------------------------------------------------------
def search_photo(parent: Path, image_path: Path, threshold: float) -> list[FaceSearchResult]:
    """Match every face in ``image_path`` against ``parent``'s index.

    Raises ``FileNotFoundError`` if the Parent Directory has no database,
    ``IndexVersionError`` for an outdated index and ``ImageLoadError`` if the
    photo cannot be decoded.
    """
    parent = Path(parent).resolve()
    with db.FaceDB(parent, read_only=True) as store:
        _check_version(store, writable=False)
        clusters = store.get_clusters()
        index = EmbeddingIndex(*store.load_embeddings())

    fe.warm_up()
    rgb, found = fe.analyze_path(Path(image_path))
    usable = [f for f in found if f.recognizable]

    results = []
    for n, (face, a) in enumerate(zip(usable, assign_faces(usable, index, threshold)), start=1):
        thumb = safe_face_thumbnail(rgb, face.facial_area)
        if a.cluster_id is not None and a.cluster_id in clusters:
            cluster = clusters[a.cluster_id]
            results.append(
                FaceSearchResult(
                    face_number=n,
                    thumbnail_png=thumb,
                    matched=True,
                    cluster_id=cluster.id,
                    folder_name=cluster.folder_name,
                    auto_name=cluster.auto_name,
                    folder_path=str(parent / cluster.folder_path),
                    similarity=similarity_percent(a.distance),
                    distance=a.distance,
                )
            )
        else:
            note = None
            if a.ambiguous and a.runner_up in clusters:
                note = "Looks similar to more than one person, so no folder was picked."
            elif not face.subject:
                note = "Background face."
            results.append(FaceSearchResult(face_number=n, thumbnail_png=thumb, matched=False, note=note))
    return results
