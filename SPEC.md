# Project Specification: Local Face-Clustering & Search Desktop App

## Role & Workflow Instructions for Kiro
Before writing any application code, follow these strict rules:
1. **Check Documentation First:** Verify the latest official APIs and breaking changes for `flet` (specifically `ft.FilePicker`, `ft.Tabs`, `ft.Slider`, `ft.Row` / `ft.GridView`, `page.run_thread`, `ft.Colors`, `ft.Icons`, and `ft.app`) and `deepface` (`DeepFace.represent`, `ArcFace`, `yunet`, `face_confidence`, `facial_area`) before writing code.
2. **Clarify Ambiguities Before Coding:** If any requirement, edge case, threshold, or UI behavior seems unclear or conflicting, **stop and ask me concise clarifying questions first** before generating implementation files.
3. **Validate & Test:** After writing the code, check for syntax errors, deprecated Flet/DeepFace attributes, SQLite connection leaks, and threading bugs. Verify imports across all modules and run a sanity check.

---

## 1. Core Objective
Build a modular, cross-platform Python desktop application that organizes unindexed photos inside a **Parent Directory** into isolated, per-person child folders (`person_0`, `person_1`, ...) using facial embeddings, stores an isolated SQLite database (`face_index.db`) inside that exact Parent Directory, and provides a second interface to query a photo (including group photos with multiple people) against that local database to locate each matching person's folder.

---

## 2. Tech Stack & Modular Project Structure

### Tech Stack
- **Language:** Python 3.10+
- **GUI Framework:** `flet` (Modern, minimal dark-mode UI; single-window tabbed layout).
- **AI / Face Embeddings:** `deepface` using `model_name="ArcFace"` and `detector_backend="yunet"`.
- **Database:** Python built-in `sqlite3` (No external DB servers, no ORM overhead).
- **Math / Image Operations:** `numpy` (L2-normalized `float32` vectors as `BLOB` in SQLite; cosine distance via dot product) and `Pillow` (`PIL` — optional/for cropping detected faces in multi-face query previews).

### Modular File Layout
Organize the codebase cleanly into separate modules with clear separation of concerns:
```text
face_indexer_app/
├── main.py         # Entry point, CLI/CWD parent directory resolution, app launch
├── db.py           # Isolated SQLite connection, schema init, CRUD, vector search queries
├── indexer.py      # DeepFace extraction, incremental clustering worker, file copy/move logic
├── ui.py           # Flet UI components, Tab 1 & Tab 2 views, background thread bindings
└── requirements.txt
```

### Strict Architectural Boundaries
- **DO NOT** combine database logic, DeepFace inference, and Flet UI controls into a single monolithic file. Keep `db.py`, `indexer.py`, and `ui.py` strictly decoupled (pass progress/status callbacks from `ui.py` into `indexer.py`).
- **DO NOT** use a global/centralized database. Every Parent Directory must remain 100% self-contained with its own `<Parent_Dir>/face_index.db` and child folders (`<Parent_Dir>/person_X/`).
- **DO NOT** require the user to pre-create person folders or manually choose an output directory—child folders are auto-generated inside the Parent Directory.
- **DO NOT** run `DeepFace.represent()` on the main UI thread; always run inference in a background worker (`page.run_thread`) with live progress updates so the UI never freezes.
- **DO NOT** scan inside already-created `person_X` child folders during indexing; only scan root-level image files directly inside the Parent Directory so incremental runs only process newly added photos.
- **DO NOT** delete/move a group photo until it has been safely copied to *all* matched person folders in that image.

---

## 3. Directory & Database Architecture

### Parent Folder Structure
```text
<Parent_Directory>/
├── face_index.db          # Auto-created isolated SQLite DB for this parent folder only
├── person_0/              # Auto-created unique folder for Person 0
│   ├── IMG_001.jpg
│   └── IMG_014.jpg
├── person_1/              # Auto-created unique folder for Person 1
│   └── IMG_002.jpg
└── (unsorted root images) # Scanned sequentially by the worker
```

### SQLite Schema (`<Parent_Directory>/face_index.db`)
Create two normalized tables automatically in `db.py` if they do not exist:
1. `clusters`:
   - `id` (`INTEGER PRIMARY KEY AUTOINCREMENT`)
   - `folder_name` (`TEXT NOT NULL UNIQUE` — e.g., `person_0`)
   - `folder_path` (`TEXT NOT NULL UNIQUE` — resolved absolute path)
2. `face_prints`:
   - `id` (`INTEGER PRIMARY KEY AUTOINCREMENT`)
   - `cluster_id` (`INTEGER NOT NULL`, Foreign Key -> `clusters.id`)
   - `image_path` (`TEXT NOT NULL` — path to the image inside the child folder)
   - `embedding` (`BLOB NOT NULL` — L2-normalized `np.float32` array bytes)

---

## 4. Functional Requirements

### A. Startup & Parent Folder Resolution (`main.py`)
- Support launching via CLI argument (`python main.py "/path/to/parent"`) OR launching directly inside a folder (`Path.cwd()`) if root-level images or `face_index.db` exist there.
- Display a persistent, minimal top header bar showing:
  - Active Parent Directory path.
  - Live index stats read from `face_index.db` (e.g., `X people folders | Y indexed face prints`, or `New folder — DB will be created on start`).
  - A **"Change Parent Folder"** button using `ft.FilePicker`.

### B. Customizable Similarity Threshold Control (`ui.py`)
- Include a clean, minimal **Similarity Threshold Slider** (`ft.Slider`) with a live numeric readout:
  - Range: `0.25` (Strict) to `0.60` (Loose), step `0.01`, default `0.40`.
  - Helper label explaining: *"Lower = stricter match (avoids mixing different people); Higher = looser match (handles different angles/lighting)."*
  - Apply this live threshold value to both **Tab 1 (Clustering)** and **Tab 2 (Face Search)**.

### C. Tab 1: Incremental Auto-Indexer & Sorter (`indexer.py` + `ui.py`)
- **UI Controls:**
  - Similarity Threshold Slider (or shared threshold control).
  - Toggle switch: **"Move files instead of copying"** (Default: `OFF` / Copy mode).
  - Primary action button: **"Start Indexing Folder"**.
  - Live progress bar + status text (`[current/total] Processing filename.jpg...`).
- **Worker Logic (`indexer.py`):**
  1. Collect root-level image files (`.jpg`, `.jpeg`, `.png`, `.webp`, `.bmp`) in `<Parent_Directory>`.
  2. Open/create `<Parent_Directory>/face_index.db` via `db.py` and load existing embeddings into memory so incremental runs merge into existing `person_X` folders.
  3. Loop sequentially through each image:
     - Extract faces with `DeepFace.represent(..., enforce_detection=True, align=True)`. Filter out detections with `face_confidence < 0.70`.
     - For each detected face, L2-normalize the embedding and compute cosine distance (`1.0 - np.dot(vec_a, vec_b)`) against all embeddings currently in `face_index.db`.
     - **If best distance <= active `threshold` (Match):** Assign to that existing `cluster_id` and folder.
     - **If no match:** Auto-create the next sequential unique child folder (`person_0`, `person_1`, ...), insert into `clusters`, and get the new `cluster_id`.
     - Save the new normalized embedding blob into `face_prints` and append it to the in-memory index immediately so subsequent images in the same batch match against it.
     - Copy the image into all matched `person_X` folders for that image (handling filename collisions safely without overwriting). If "Move" mode is enabled, delete the root image only after all copies succeed.
  4. Commit transactions cleanly and trigger a UI callback to refresh the top bar stats.

### D. Tab 2: Multi-Face Query Photo & Locate Person Folders (`indexer.py` + `ui.py`)
- **UI Controls:**
  - **"Select Query Photo"** button (`ft.FilePicker` filtered to images).
  - Image preview of the selected query photo.
  - Scrollable list/cards of **all detected faces** in the query photo.
- **Multi-Face Search Logic:**
  - Extract **all** faces in the query photo using `DeepFace.represent(..., enforce_detection=True, align=True)` (filtering `face_confidence >= 0.70`).
  - For **each detected face** (`Face #1`, `Face #2`, etc.):
    - Optionally crop the face thumbnail using `facial_area` from DeepFace so the user can visually see which person each result corresponds to.
    - Compare its L2-normalized embedding against `<Parent_Directory>/face_index.db` using the active threshold.
    - **If matched (`distance <= threshold`):** Display a result card showing the face crop/label, matched folder name (`person_X`), similarity percentage (`%`), selectable full folder path, and an **"Open Folder"** button (`os.startfile` on Windows, `open` on macOS, `xdg-open` on Linux).
    - **If unmatched:** Display a clean card stating *"Face #N: No matching person found in this folder's index."*

---

## 5. UI / UX Design Guidelines
- **Style:** Modern, minimal, clean spacing (`padding=20`), dark theme (`ft.ThemeMode.DARK`), subtle card containers (`SURFACE_CONTAINER_HIGHEST`), clear typography hierarchy, and zero visual clutter.
- **Error Handling:** Gracefully handle images with no detectable faces (`ValueError` from DeepFace), corrupted image files, empty parent folders, and missing/empty databases without crashing the worker thread.

---

## 6. First Step
Review this specification, check the `flet`, `deepface`, and `Pillow` documentation for API accuracy, and **ask me any clarifying questions** if anything is ambiguous before creating the project structure and code.
