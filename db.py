"""SQLite storage for one Parent Directory.

Every Parent Directory owns its own ``face_index.db``. Paths are stored relative
to the Parent Directory (POSIX separators) so the folder stays valid if it is
moved or renamed.

Connections are opened per operation and closed by the caller (``FaceDB`` is a
context manager). A connection is never shared across threads.
"""

from __future__ import annotations

import re
import sqlite3
from dataclasses import dataclass
from pathlib import Path

import numpy as np

DB_FILENAME = "face_index.db"
GROUPS_DIRNAME = "together"
EMBEDDING_DTYPE = np.float32
PERSON_PREFIX = "person_"
PERSON_RE = re.compile(rf"^{PERSON_PREFIX}(\d+)$", re.IGNORECASE)

_SCHEMA = """
CREATE TABLE IF NOT EXISTS clusters (
    id          INTEGER PRIMARY KEY AUTOINCREMENT,
    folder_name TEXT NOT NULL UNIQUE,   -- current folder name: auto name or the user's tag
    folder_path TEXT NOT NULL UNIQUE,   -- relative to the Parent Directory
    auto_name   TEXT,                   -- permanent generated name, e.g. person_0
    thumbnail   BLOB                    -- PNG face crop of the first face seen
);

CREATE TABLE IF NOT EXISTS face_prints (
    id         INTEGER PRIMARY KEY AUTOINCREMENT,
    cluster_id INTEGER NOT NULL REFERENCES clusters(id) ON DELETE CASCADE,
    image_path TEXT NOT NULL,
    embedding  BLOB NOT NULL,
    is_core    INTEGER NOT NULL DEFAULT 1,  -- 1 = clear face, used to match other photos
    quality    REAL
);

CREATE INDEX IF NOT EXISTS idx_face_prints_cluster ON face_prints(cluster_id);

CREATE TABLE IF NOT EXISTS meta (
    key   TEXT PRIMARY KEY,
    value TEXT NOT NULL
);

-- One row per combination of people photographed together.
CREATE TABLE IF NOT EXISTS groups (
    id          INTEGER PRIMARY KEY AUTOINCREMENT,
    member_key  TEXT NOT NULL UNIQUE,   -- sorted cluster ids, e.g. "3,7"
    folder_path TEXT NOT NULL UNIQUE    -- e.g. together/person_0 + person_3
);

CREATE TABLE IF NOT EXISTS processed_files (
    rel_path     TEXT PRIMARY KEY,
    size         INTEGER NOT NULL,
    mtime        REAL NOT NULL,
    status       TEXT NOT NULL,
    processed_at TEXT NOT NULL DEFAULT (datetime('now'))
);
"""

# processed_files.status values
STATUS_INDEXED = "indexed"
STATUS_NO_FACES = "no_faces"
STATUS_ERROR = "error"


@dataclass(frozen=True)
class Cluster:
    id: int
    folder_name: str
    folder_path: str  # relative to the Parent Directory
    auto_name: str

    @property
    def is_tagged(self) -> bool:
        return self.folder_name != self.auto_name

    @property
    def auto_index(self) -> int:
        m = PERSON_RE.match(self.auto_name)
        return int(m.group(1)) if m else self.id


@dataclass(frozen=True)
class Group:
    id: int
    member_ids: tuple[int, ...]
    folder_path: str


@dataclass(frozen=True)
class PersonInfo:
    cluster: Cluster
    face_prints: int
    photos: int
    thumbnail: bytes | None


@dataclass(frozen=True)
class IndexStats:
    clusters: int
    face_prints: int


def db_path(parent: Path) -> Path:
    return Path(parent) / DB_FILENAME


def to_rel(parent: Path, path: Path) -> str:
    """Path relative to the Parent Directory, with forward slashes."""
    return Path(path).resolve().relative_to(Path(parent).resolve()).as_posix()


def member_key(cluster_ids) -> str:
    return ",".join(str(i) for i in sorted(set(cluster_ids)))


def embedding_to_blob(vec: np.ndarray) -> bytes:
    return np.ascontiguousarray(vec, dtype=EMBEDDING_DTYPE).tobytes()


def blob_to_embedding(blob: bytes) -> np.ndarray:
    return np.frombuffer(blob, dtype=EMBEDDING_DTYPE)


def read_stats(parent: Path) -> IndexStats | None:
    """Read counts without creating the database. Returns None if no DB exists."""
    path = db_path(parent)
    if not path.is_file():
        return None
    conn = None
    try:
        conn = sqlite3.connect(f"{path.resolve().as_uri()}?mode=ro", uri=True)
        clusters = conn.execute("SELECT COUNT(*) FROM clusters").fetchone()[0]
        prints = conn.execute("SELECT COUNT(*) FROM face_prints").fetchone()[0]
        return IndexStats(clusters=clusters, face_prints=prints)
    except sqlite3.Error:
        # File exists but has no schema yet (or is unreadable): treat as empty.
        return IndexStats(clusters=0, face_prints=0)
    finally:
        if conn is not None:
            conn.close()


class FaceDB:
    """A single connection to ``<parent>/face_index.db``.

    ``read_only=True`` opens an existing database without creating it or its
    schema (used by the search tab). Raises ``FileNotFoundError`` if missing.
    """

    def __init__(self, parent: Path, read_only: bool = False) -> None:
        self.parent = Path(parent).resolve()
        path = db_path(self.parent)
        if read_only:
            if not path.is_file():
                raise FileNotFoundError(path)
            self.conn = sqlite3.connect(f"{path.as_uri()}?mode=ro", uri=True)
        else:
            self.conn = sqlite3.connect(path)
            self.conn.execute("PRAGMA foreign_keys = ON")
            self.conn.execute("PRAGMA journal_mode = WAL")
            self.conn.executescript(_SCHEMA)
            self._migrate()
            self.conn.commit()

    def _migrate(self) -> None:
        """Bring databases created by earlier versions of the app up to date."""
        cols = {r[1] for r in self.conn.execute("PRAGMA table_info(clusters)")}
        if "auto_name" not in cols:
            self.conn.execute("ALTER TABLE clusters ADD COLUMN auto_name TEXT")
        if "thumbnail" not in cols:
            self.conn.execute("ALTER TABLE clusters ADD COLUMN thumbnail BLOB")
        self.conn.execute("UPDATE clusters SET auto_name = folder_name WHERE auto_name IS NULL")
        self.conn.execute(
            "CREATE UNIQUE INDEX IF NOT EXISTS idx_clusters_auto_name ON clusters(auto_name)"
        )
        fcols = {r[1] for r in self.conn.execute("PRAGMA table_info(face_prints)")}
        if "is_core" not in fcols:
            self.conn.execute(
                "ALTER TABLE face_prints ADD COLUMN is_core INTEGER NOT NULL DEFAULT 1"
            )
        if "quality" not in fcols:
            self.conn.execute("ALTER TABLE face_prints ADD COLUMN quality REAL")

    # -- meta ----------------------------------------------------------------
    def get_meta(self, key: str) -> str | None:
        try:
            row = self.conn.execute("SELECT value FROM meta WHERE key = ?", (key,)).fetchone()
        except sqlite3.OperationalError:  # read-only DB from an older version
            return None
        return row[0] if row else None

    def set_meta(self, key: str, value: str) -> None:
        self.conn.execute(
            "INSERT INTO meta (key, value) VALUES (?, ?) "
            "ON CONFLICT(key) DO UPDATE SET value = excluded.value",
            (key, value),
        )

    def face_print_count(self) -> int:
        return self.conn.execute("SELECT COUNT(*) FROM face_prints").fetchone()[0]

    # -- lifecycle ---------------------------------------------------------
    def close(self) -> None:
        self.conn.close()

    def __enter__(self) -> "FaceDB":
        return self

    def __exit__(self, exc_type, exc, tb) -> None:
        if exc_type is not None:
            self.conn.rollback()
        self.close()

    def commit(self) -> None:
        self.conn.commit()

    def rollback(self) -> None:
        self.conn.rollback()

    # -- clusters ----------------------------------------------------------
    def get_clusters(self) -> dict[int, Cluster]:
        rows = self.conn.execute(
            "SELECT id, folder_name, folder_path, COALESCE(auto_name, folder_name) FROM clusters"
        ).fetchall()
        return {r[0]: Cluster(*r) for r in rows}

    def get_cluster(self, cluster_id: int) -> Cluster | None:
        return self.get_clusters().get(cluster_id)

    def next_person_index(self) -> int:
        """Next free ``person_N`` index. Never reuses a number seen in the DB or on disk."""
        used: set[int] = set()
        for name, auto in self.conn.execute("SELECT folder_name, auto_name FROM clusters"):
            for n in (name, auto):
                m = PERSON_RE.match(n or "")
                if m:
                    used.add(int(m.group(1)))
        for entry in self.parent.iterdir():
            m = PERSON_RE.match(entry.name)
            if m:
                used.add(int(m.group(1)))
        return max(used) + 1 if used else 0

    def create_cluster(self, thumbnail: bytes | None = None) -> Cluster:
        """Insert a new ``person_N`` cluster row. Does not create the folder."""
        name = f"{PERSON_PREFIX}{self.next_person_index()}"
        cur = self.conn.execute(
            "INSERT INTO clusters (folder_name, folder_path, auto_name, thumbnail) "
            "VALUES (?, ?, ?, ?)",
            (name, name, name, thumbnail),
        )
        return Cluster(id=cur.lastrowid, folder_name=name, folder_path=name, auto_name=name)

    def set_cluster_folder(self, cluster_id: int, folder_name: str, folder_path: str) -> None:
        """Point a cluster at a renamed folder and rewrite its face print paths."""
        old = self.get_cluster(cluster_id)
        if old is None:
            raise KeyError(cluster_id)
        self.conn.execute(
            "UPDATE clusters SET folder_name = ?, folder_path = ? WHERE id = ?",
            (folder_name, folder_path, cluster_id),
        )
        prefix = old.folder_path + "/"
        self.conn.execute(
            "UPDATE face_prints SET image_path = ? || substr(image_path, ?) "
            "WHERE cluster_id = ? AND substr(image_path, 1, ?) = ?",
            (folder_path + "/", len(prefix) + 1, cluster_id, len(prefix), prefix),
        )

    def list_people(self) -> list[PersonInfo]:
        rows = self.conn.execute(
            "SELECT c.id, c.folder_name, c.folder_path, COALESCE(c.auto_name, c.folder_name), "
            "       c.thumbnail, COUNT(f.id), COUNT(DISTINCT f.image_path) "
            "FROM clusters c LEFT JOIN face_prints f ON f.cluster_id = c.id "
            "GROUP BY c.id"
        ).fetchall()
        people = [
            PersonInfo(cluster=Cluster(r[0], r[1], r[2], r[3]), thumbnail=r[4],
                       face_prints=r[5], photos=r[6])
            for r in rows
        ]
        people.sort(key=lambda p: (not p.cluster.is_tagged, p.cluster.auto_index))
        return people

    # -- groups ------------------------------------------------------------
    def get_groups(self) -> dict[str, Group]:
        rows = self.conn.execute("SELECT id, member_key, folder_path FROM groups").fetchall()
        return {
            r[1]: Group(id=r[0], member_ids=tuple(int(x) for x in r[1].split(",")), folder_path=r[2])
            for r in rows
        }

    def create_group(self, key: str, folder_path: str) -> Group:
        cur = self.conn.execute(
            "INSERT INTO groups (member_key, folder_path) VALUES (?, ?)", (key, folder_path)
        )
        return Group(id=cur.lastrowid, member_ids=tuple(int(x) for x in key.split(",")),
                     folder_path=folder_path)

    def set_group_folder(self, group_id: int, folder_path: str) -> None:
        self.conn.execute("UPDATE groups SET folder_path = ? WHERE id = ?", (folder_path, group_id))

    # -- face prints -------------------------------------------------------
    def add_face_print(
        self, cluster_id: int, image_rel_path: str, vec: np.ndarray,
        is_core: bool = True, quality: float | None = None,
    ) -> int:
        cur = self.conn.execute(
            "INSERT INTO face_prints (cluster_id, image_path, embedding, is_core, quality) "
            "VALUES (?, ?, ?, ?, ?)",
            (cluster_id, image_rel_path, embedding_to_blob(vec), int(is_core), quality),
        )
        return cur.lastrowid

    def load_embeddings(self) -> tuple[np.ndarray, np.ndarray]:
        """Core prints only: ``(cluster_ids[N], matrix[N, D])``. Empty arrays if none."""
        rows = self.conn.execute(
            "SELECT cluster_id, embedding FROM face_prints WHERE is_core = 1"
        ).fetchall()
        if not rows:
            return np.empty(0, dtype=np.int64), np.empty((0, 0), dtype=EMBEDDING_DTYPE)
        ids = np.fromiter((r[0] for r in rows), dtype=np.int64, count=len(rows))
        matrix = np.vstack([blob_to_embedding(r[1]) for r in rows])
        return ids, matrix

    # -- processed files ---------------------------------------------------
    def is_processed(self, rel_path: str, size: int, mtime: float) -> bool:
        row = self.conn.execute(
            "SELECT size, mtime FROM processed_files WHERE rel_path = ?", (rel_path,)
        ).fetchone()
        return row is not None and row[0] == size and abs(row[1] - mtime) < 1e-3

    def mark_processed(self, rel_path: str, size: int, mtime: float, status: str) -> None:
        self.conn.execute(
            "INSERT INTO processed_files (rel_path, size, mtime, status) VALUES (?, ?, ?, ?) "
            "ON CONFLICT(rel_path) DO UPDATE SET size = excluded.size, mtime = excluded.mtime, "
            "status = excluded.status, processed_at = datetime('now')",
            (rel_path, size, mtime, status),
        )
