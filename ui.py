"""Flet UI: header bar, shared threshold control, and four tabs:
Index & Sort, Find People, Live Finder (no index), People (name/tag folders).

Flet 1.x notes:
- Sync handlers run on the event loop, so all face/disk work goes through
  ``page.run_thread``.
- Workers only set control properties. ``update()`` must run on the loop, so
  workers call ``self._refresh()`` which schedules ``page.update()`` with
  ``page.run_task``.
"""

from __future__ import annotations

import threading
import time
from pathlib import Path

import flet as ft

import db
import finder
import indexer

THRESHOLD_MIN = 0.25
THRESHOLD_MAX = 0.68
THRESHOLD_STEP = 0.01
THRESHOLD_DEFAULT = 0.50

PAD = 20
CARD_BG = ft.Colors.SURFACE_CONTAINER_HIGHEST
ITEM_BG = ft.Colors.SURFACE_CONTAINER
MUTED = ft.Colors.ON_SURFACE_VARIANT


def _card(content: ft.Control, **kwargs) -> ft.Container:
    return ft.Container(content=content, bgcolor=CARD_BG, border_radius=12, padding=PAD, **kwargs)


def _thumb(png: bytes | None, size: int = 72) -> ft.Control:
    if png:
        return ft.Image(src=png, width=size, height=size, fit=ft.BoxFit.COVER, border_radius=8)
    return ft.Container(
        width=size, height=size, border_radius=8, bgcolor=ft.Colors.SURFACE,
        alignment=ft.Alignment.CENTER, content=ft.Icon(ft.Icons.FACE, color=MUTED),
    )


class FaceIndexerApp:
    def __init__(self, page: ft.Page, parent: Path | None, startup_error: str | None = None):
        self.page = page
        self.parent: Path | None = parent
        self.busy = False
        self.stop_event = threading.Event()
        self._indexing = False
        self._tag_buttons: list[ft.Control] = []
        self.finder_stop = threading.Event()
        self._finding = False
        self.references: list[finder.Reference] = []
        self.finder_dir: Path | None = parent
        self.finder_matches: list[finder.FinderMatch] = []
        self._last_push = 0.0

        # Services must stay referenced or Flet unregisters them.
        self.dir_picker = ft.FilePicker()
        self.photo_picker = ft.FilePicker()
        self.ref_picker = ft.FilePicker()
        self.finder_dir_picker = ft.FilePicker()
        self.export_picker = ft.FilePicker()

        self._build_header(startup_error)
        self._build_index_tab()
        self._build_search_tab()
        self._build_finder_tab()
        self._build_people_tab()

        tabs = ft.Tabs(
            length=4,
            selected_index=0,
            expand=True,
            content=ft.Column(
                expand=True,
                controls=[
                    ft.TabBar(
                        tabs=[
                            ft.Tab(label="Index & Sort", icon=ft.Icons.FOLDER_SPECIAL),
                            ft.Tab(label="Find People", icon=ft.Icons.PERSON_SEARCH),
                            ft.Tab(label="Live Finder", icon=ft.Icons.MANAGE_SEARCH),
                            ft.Tab(label="People", icon=ft.Icons.BADGE),
                        ]
                    ),
                    ft.TabBarView(
                        expand=True,
                        controls=[self.index_view, self.search_view, self.finder_view, self.people_view],
                    ),
                ],
            ),
        )

        page.title = "Face Indexer"
        page.theme_mode = ft.ThemeMode.DARK
        page.dark_theme = ft.Theme(color_scheme_seed=ft.Colors.INDIGO)
        page.padding = PAD
        page.window.min_width = 860
        page.window.min_height = 660
        page.add(ft.Column(expand=True, spacing=16, controls=[self.header, tabs]))
        self._refresh_header()
        self._sync_enabled()
        self._load_people()

    # ------------------------------------------------------------------
    # Thread-safe refresh
    # ------------------------------------------------------------------
    async def _flush(self) -> None:
        self.page.update()

    def _refresh(self) -> None:
        """Push pending property changes to the client from any thread."""
        self._last_push = time.monotonic()
        self.page.run_task(self._flush)

    def _refresh_throttled(self, interval: float = 0.3) -> None:
        if time.monotonic() - self._last_push >= interval:
            self._refresh()

    @property
    def threshold(self) -> float:
        return round(float(self.threshold_slider.value), 2)

    def _set_busy(self, busy: bool) -> None:
        self.busy = busy
        self._sync_enabled()

    def _sync_enabled(self) -> None:
        no_parent = self.parent is None
        self.change_btn.disabled = self.busy
        self.threshold_slider.disabled = self.busy
        self.start_btn.disabled = self.busy or no_parent
        self.stop_btn.visible = self.busy and self._indexing
        self.stop_btn.disabled = self.stop_event.is_set()
        self.move_switch.disabled = self.busy
        self.select_photo_btn.disabled = self.busy or no_parent
        self.people_refresh_btn.disabled = self.busy or no_parent
        for btn in self._tag_buttons:
            btn.disabled = self.busy
        if hasattr(self, "finder_start_btn"):
            self._sync_finder()

    # ------------------------------------------------------------------
    # Header
    # ------------------------------------------------------------------
    def _build_header(self, startup_error: str | None) -> None:
        self.path_text = ft.Text(size=15, weight=ft.FontWeight.W_600, selectable=True)
        self.stats_text = ft.Text(size=13, color=MUTED)
        self.header_error = ft.Text(
            startup_error or "", color=ft.Colors.ERROR, size=13, visible=bool(startup_error)
        )
        self.change_btn = ft.Button(
            content="Change Parent Folder",
            icon=ft.Icons.FOLDER_OPEN,
            on_click=self._on_change_parent,
        )

        steps = round((THRESHOLD_MAX - THRESHOLD_MIN) / THRESHOLD_STEP)
        self.threshold_value = ft.Text(f"{THRESHOLD_DEFAULT:.2f}", size=15, weight=ft.FontWeight.W_600)
        self.threshold_slider = ft.Slider(
            min=THRESHOLD_MIN,
            max=THRESHOLD_MAX,
            divisions=steps,
            value=THRESHOLD_DEFAULT,
            label="{value}",
            expand=True,
            on_change=self._on_threshold_change,
        )

        self.header = _card(
            ft.Column(
                spacing=10,
                controls=[
                    ft.Row(
                        vertical_alignment=ft.CrossAxisAlignment.CENTER,
                        controls=[
                            ft.Icon(ft.Icons.FOLDER, color=ft.Colors.PRIMARY),
                            ft.Column(
                                expand=True,
                                spacing=2,
                                controls=[self.path_text, self.stats_text, self.header_error],
                            ),
                            self.change_btn,
                        ],
                    ),
                    ft.Divider(height=1),
                    ft.Row(
                        vertical_alignment=ft.CrossAxisAlignment.CENTER,
                        controls=[
                            ft.Text("Similarity threshold", size=13),
                            ft.Text("Strict", size=12, color=MUTED),
                            self.threshold_slider,
                            ft.Text("Loose", size=12, color=MUTED),
                            ft.Container(self.threshold_value, width=44),
                        ],
                    ),
                    ft.Text(
                        "Lower = stricter match (avoids mixing different people); "
                        "Higher = looser match (handles different angles/lighting). "
                        f"Matches at or below {indexer.MIN_SIMILARITY:.0f}% similarity are always skipped.",
                        size=12,
                        color=MUTED,
                    ),
                ],
            )
        )

    def _refresh_header(self) -> None:
        if self.parent is None:
            self.path_text.value = "No Parent Directory selected"
            self.stats_text.value = "Choose a folder that contains your photos."
            return
        self.path_text.value = str(self.parent)
        stats = db.read_stats(self.parent)
        pending = len(indexer.list_root_images(self.parent))
        root = f"{pending} image{'s' if pending != 1 else ''} in root"
        if stats is None:
            self.stats_text.value = f"New folder — DB will be created on start  ·  {root}"
        else:
            self.stats_text.value = (
                f"{stats.clusters} people folders | {stats.face_prints} indexed face prints  ·  {root}"
            )

    def _on_threshold_change(self, e: ft.Event[ft.Slider]) -> None:
        self.threshold_value.value = f"{self.threshold:.2f}"

    async def _on_change_parent(self, e) -> None:
        if self.busy:
            return
        path = await self.dir_picker.get_directory_path(dialog_title="Choose Parent Folder")
        if not path:
            return
        new_parent = Path(path).resolve()
        if not new_parent.is_dir():
            self.header_error.value = f"Folder not found: {new_parent}"
            self.header_error.visible = True
            return
        self.parent = new_parent
        self.header_error.visible = False
        if not self._finding:
            self.finder_dir = new_parent
            self.finder_dir_text.value = str(new_parent)
        self._reset_index_tab()
        self._reset_search_tab()
        self._refresh_header()
        self._sync_enabled()
        self._load_people()

    # ------------------------------------------------------------------
    # Tab 1: Index & Sort
    # ------------------------------------------------------------------
    def _build_index_tab(self) -> None:
        self.move_switch = ft.Switch(label="Move files instead of copying", value=False)
        self.start_btn = ft.FilledButton(
            content="Start Indexing Folder",
            icon=ft.Icons.PLAY_ARROW,
            on_click=self._on_start_indexing,
        )
        self.stop_btn = ft.OutlinedButton(
            content="Stop",
            icon=ft.Icons.STOP,
            visible=False,
            on_click=self._on_stop_indexing,
        )
        self.progress = ft.ProgressBar(value=0, border_radius=4)
        self.status_text = ft.Text("Idle.", size=13, color=MUTED)
        self.summary_list = ft.ListView(expand=True, spacing=4)

        self.index_view = ft.Container(
            padding=ft.Padding.only(top=PAD),
            content=ft.Column(
                expand=True,
                spacing=16,
                controls=[
                    _card(
                        ft.Column(
                            spacing=14,
                            controls=[
                                ft.Text(
                                    "Sorts root-level photos into one folder per person. Photos with "
                                    "several people also go into a shared folder under 'together'. "
                                    "Background people are ignored, and faces that look like more than "
                                    "one person are left unsorted instead of guessed.",
                                    size=13,
                                    color=MUTED,
                                ),
                                ft.Row(
                                    alignment=ft.MainAxisAlignment.SPACE_BETWEEN,
                                    controls=[
                                        self.move_switch,
                                        ft.Row([self.stop_btn, self.start_btn]),
                                    ],
                                ),
                                self.progress,
                                self.status_text,
                            ],
                        )
                    ),
                    _card(self.summary_list, expand=True),
                ],
            ),
        )

    def _reset_index_tab(self) -> None:
        self.progress.value = 0
        self.status_text.value = "Idle."
        self.summary_list.controls.clear()

    def _on_start_indexing(self, e) -> None:
        if self.busy or self.parent is None:
            return
        if not self.parent.is_dir():
            self.status_text.value = f"Folder not found: {self.parent}"
            return
        self.stop_event.clear()
        self._indexing = True
        self._set_busy(True)
        self._reset_index_tab()
        self.progress.value = None  # indeterminate while models load
        self.status_text.value = "Starting..."
        self.page.run_thread(
            self._index_worker, self.parent, self.threshold, bool(self.move_switch.value)
        )

    def _on_stop_indexing(self, e) -> None:
        self.stop_event.set()
        self.stop_btn.disabled = True
        self.status_text.value = "Stopping after the current photo..."

    def _index_progress(self, current: int, total: int, message: str) -> None:
        if total:
            self.progress.value = current / total
            self.status_text.value = f"[{current}/{total}] {message}"
        else:
            self.status_text.value = message
        if self.stop_event.is_set() and message != "Stopped.":
            self.status_text.value += "  (stopping after this photo)"
        self._refresh()

    def _index_worker(self, parent: Path, threshold: float, move: bool) -> None:
        try:
            summary = indexer.run_indexing(
                parent, threshold, move, self._index_progress, self.stop_event
            )
            self._show_summary(summary)
            if not summary.stopped:
                self.progress.value = 1 if summary.total else 0
        except indexer.IndexVersionError as ex:
            self.progress.value = 0
            self.status_text.value = str(ex)
        except Exception as ex:  # noqa: BLE001 - never kill silently
            self.progress.value = 0
            self.status_text.value = f"Indexing failed: {type(ex).__name__}: {ex}"
        finally:
            self._indexing = False
            self.stop_event.clear()
            self._set_busy(False)
            if parent == self.parent:
                self._refresh_header()
                self._load_people(refresh=False)
            self._refresh()

    def _show_summary(self, s: indexer.IndexSummary) -> None:
        if s.total == 0:
            self.status_text.value = "No images found in the root of this folder."
            return
        prefix = "Stopped." if s.stopped else "Done."
        self.status_text.value = (
            f"{prefix} {s.indexed_images} photo(s) sorted, {s.faces_added} face(s) indexed, "
            f"{s.new_people} new person folder(s), {s.group_photos} group photo(s). "
            f"{s.skipped} already processed."
        )
        lines = self.summary_list.controls
        if s.ignored_faces:
            lines.append(ft.Text(f"Ignored {s.ignored_faces} background face(s).", size=13, color=MUTED))
        if s.unclear_faces:
            lines.append(ft.Text(
                f"Skipped {s.unclear_faces} face(s) too small, blurry or turned away to identify reliably.",
                size=13, color=MUTED))
        if s.uncertain_faces:
            lines.append(ft.Text(
                f"Left {s.uncertain_faces} face(s) unsorted because they looked similar to more than "
                "one person (no guessing).", size=13, color=MUTED))
        if s.no_faces:
            lines.append(ft.Text(f"No sortable face ({len(s.no_faces)}) — left in place:", weight=ft.FontWeight.W_600))
            lines.extend(ft.Text(f"  {n}", size=12, color=MUTED, selectable=True) for n in s.no_faces)
        if s.errors:
            lines.append(ft.Text(f"Errors ({len(s.errors)}):", weight=ft.FontWeight.W_600, color=ft.Colors.ERROR))
            lines.extend(ft.Text(f"  {m}", size=12, color=MUTED, selectable=True) for m in s.errors)
        if not lines:
            lines.append(ft.Text("All photos processed without issues.", size=13, color=MUTED))

    # ------------------------------------------------------------------
    # Tab 2: Find People
    # ------------------------------------------------------------------
    def _build_search_tab(self) -> None:
        self.select_photo_btn = ft.FilledButton(
            content="Select Query Photo",
            icon=ft.Icons.IMAGE_SEARCH,
            on_click=self._on_select_photo,
        )
        self.search_status = ft.Text("Pick a photo to find which person folders it matches.", size=13, color=MUTED)
        self.search_ring = ft.ProgressRing(width=18, height=18, stroke_width=2, visible=False)
        self.preview = ft.Image(src=b"", fit=ft.BoxFit.CONTAIN, expand=True, visible=False)
        self.preview_placeholder = ft.Container(
            expand=True,
            alignment=ft.Alignment.CENTER,
            content=ft.Icon(ft.Icons.IMAGE_OUTLINED, size=64, color=MUTED),
        )
        self.results_list = ft.ListView(expand=True, spacing=10)

        self.search_view = ft.Container(
            padding=ft.Padding.only(top=PAD),
            content=ft.Row(
                expand=True,
                spacing=16,
                vertical_alignment=ft.CrossAxisAlignment.STRETCH,
                controls=[
                    _card(
                        ft.Column(
                            expand=True,
                            spacing=14,
                            controls=[
                                ft.Row([self.select_photo_btn, self.search_ring]),
                                self.search_status,
                                ft.Stack(expand=True, controls=[self.preview_placeholder, self.preview]),
                            ],
                        ),
                        expand=1,
                    ),
                    _card(
                        ft.Column(
                            expand=True,
                            spacing=12,
                            controls=[
                                ft.Text("Detected faces", size=15, weight=ft.FontWeight.W_600),
                                self.results_list,
                            ],
                        ),
                        expand=1,
                    ),
                ],
            ),
        )

    def _reset_search_tab(self) -> None:
        self.preview.visible = False
        self.preview_placeholder.visible = True
        self.results_list.controls.clear()
        self.search_status.value = "Pick a photo to find which person folders it matches."

    async def _on_select_photo(self, e) -> None:
        if self.busy or self.parent is None:
            return
        files = await self.photo_picker.pick_files(
            dialog_title="Select Query Photo",
            file_type=ft.FilePickerFileType.CUSTOM,
            allowed_extensions=sorted(ext.lstrip(".") for ext in indexer.IMAGE_EXTENSIONS),
            allow_multiple=False,
        )
        if not files or not files[0].path:
            return
        self._set_busy(True)
        self._reset_search_tab()
        self.search_ring.visible = True
        self.search_status.value = "Detecting faces..."
        self.page.run_thread(self._search_worker, self.parent, Path(files[0].path), self.threshold)

    def _search_worker(self, parent: Path, photo: Path, threshold: float) -> None:
        try:
            try:
                self.preview.src = indexer.preview_png(photo)
                self.preview.visible = True
                self.preview_placeholder.visible = False
                self._refresh()
            except indexer.ImageLoadError as ex:
                self.search_status.value = f"Could not open {photo.name}: {ex}"
                return

            try:
                results = indexer.search_photo(parent, photo, threshold)
            except FileNotFoundError:
                self.search_status.value = (
                    "This folder has no face index yet. Run 'Start Indexing Folder' first."
                )
                return
            except indexer.IndexVersionError as ex:
                self.search_status.value = str(ex)
                return

            self.results_list.controls = [self._result_card(r) for r in results]
            if not results:
                self.search_status.value = f"{photo.name}: no faces detected."
            else:
                matched = sum(r.matched for r in results)
                self.search_status.value = (
                    f"{photo.name}: {len(results)} face(s) detected, {matched} matched "
                    f"(threshold {threshold:.2f})."
                )
        except Exception as ex:  # noqa: BLE001
            self.search_status.value = f"Search failed: {type(ex).__name__}: {ex}"
        finally:
            self.search_ring.visible = False
            self._set_busy(False)
            self._refresh()

    def _result_card(self, r: indexer.FaceSearchResult) -> ft.Container:
        thumb = _thumb(r.thumbnail_png)
        if not r.matched:
            text = f"Face #{r.face_number}: No matching person found in this folder's index."
            if r.note:
                text += f" {r.note}"
            body = ft.Text(text, size=13, color=MUTED)
            return ft.Container(
                bgcolor=ITEM_BG, border_radius=10, padding=12,
                content=ft.Row([thumb, ft.Container(body, expand=True)],
                               vertical_alignment=ft.CrossAxisAlignment.CENTER),
            )

        folder = r.folder_path
        return ft.Container(
            bgcolor=ITEM_BG,
            border_radius=10,
            padding=12,
            content=ft.Row(
                vertical_alignment=ft.CrossAxisAlignment.CENTER,
                controls=[
                    thumb,
                    ft.Column(
                        expand=True,
                        spacing=2,
                        controls=[
                            ft.Text(f"Face #{r.face_number}  →  {r.folder_name}", size=15, weight=ft.FontWeight.W_600),
                            ft.Text(f"{r.similarity:.1f}% similar  (distance {r.distance:.3f})", size=12, color=MUTED),
                            ft.Text(folder, size=12, selectable=True),
                        ],
                    ),
                    ft.OutlinedButton(
                        content="Open Folder",
                        icon=ft.Icons.FOLDER_OPEN,
                        on_click=lambda e, p=folder: self._open_folder(p, self.search_status),
                    ),
                ],
            ),
        )

    def _open_folder(self, path: str, status: ft.Text) -> None:
        try:
            indexer.open_path(path)
        except Exception as ex:  # noqa: BLE001
            status.value = f"Could not open: {ex}"

    # ------------------------------------------------------------------
    # Tab 3: Live Finder (no index; scan a folder for one person)
    # ------------------------------------------------------------------
    def _build_finder_tab(self) -> None:
        self.add_ref_btn = ft.FilledButton(
            content="Add Reference Photos", icon=ft.Icons.ADD_A_PHOTO, on_click=self._on_add_refs
        )
        self.clear_refs_btn = ft.TextButton(content="Clear", on_click=self._on_clear_refs)
        self.ref_row = ft.Row(wrap=True, spacing=8, run_spacing=8)
        self.finder_dir_text = ft.Text(
            str(self.finder_dir) if self.finder_dir else "No folder chosen", size=12, selectable=True
        )
        self.finder_dir_btn = ft.OutlinedButton(
            content="Choose Folder", icon=ft.Icons.FOLDER_OPEN, on_click=self._on_choose_finder_dir
        )
        self.recursive_switch = ft.Switch(label="Include subfolders", value=True)
        self.skip_app_switch = ft.Switch(label="Skip person/together folders", value=True)
        self.mode_group = ft.RadioGroup(
            value=finder.MODE_ALL,
            content=ft.Column(
                spacing=0,
                controls=[
                    ft.Radio(value=finder.MODE_ALL, label="Alone or with others"),
                    ft.Radio(value=finder.MODE_SOLO, label="Alone only"),
                    ft.Radio(value=finder.MODE_GROUP, label="With others only"),
                ],
            ),
        )
        self.finder_start_btn = ft.FilledButton(
            content="Start Search", icon=ft.Icons.PLAY_ARROW, on_click=self._on_start_finder
        )
        self.finder_stop_btn = ft.OutlinedButton(
            content="Stop", icon=ft.Icons.STOP, visible=False, on_click=self._on_stop_finder
        )
        self.export_btn = ft.OutlinedButton(
            content="Copy Results to Folder", icon=ft.Icons.DRIVE_FILE_MOVE, on_click=self._on_export
        )
        self.finder_status = ft.Text(
            "Add 1-5 clear photos of the client (different angles help), then start the search.",
            size=13, color=MUTED,
        )
        self.finder_grid = ft.GridView(
            expand=True, max_extent=200, child_aspect_ratio=0.82, spacing=10, run_spacing=10
        )

        controls_col = ft.Column(
            spacing=12,
            scroll=ft.ScrollMode.AUTO,
            controls=[
                ft.Text("Reference photos", size=15, weight=ft.FontWeight.W_600),
                ft.Row([self.add_ref_btn, self.clear_refs_btn]),
                self.ref_row,
                ft.Divider(height=1),
                ft.Text("Search in", size=15, weight=ft.FontWeight.W_600),
                self.finder_dir_text,
                self.finder_dir_btn,
                self.recursive_switch,
                self.skip_app_switch,
                ft.Divider(height=1),
                ft.Text("Photos to include", size=15, weight=ft.FontWeight.W_600),
                self.mode_group,
                ft.Text("Background people are never counted as a match.", size=12, color=MUTED),
                ft.Divider(height=1),
                ft.Row([self.finder_start_btn, self.finder_stop_btn]),
                self.export_btn,
            ],
        )
        self.finder_view = ft.Container(
            padding=ft.Padding.only(top=PAD),
            content=ft.Row(
                expand=True,
                spacing=16,
                vertical_alignment=ft.CrossAxisAlignment.STRETCH,
                controls=[
                    _card(controls_col, width=340),
                    _card(
                        ft.Column(expand=True, spacing=12, controls=[self.finder_status, self.finder_grid]),
                        expand=True,
                    ),
                ],
            ),
        )
        self._sync_finder()

    def _sync_finder(self) -> None:
        idle = not self.busy
        self.add_ref_btn.disabled = not idle
        self.clear_refs_btn.disabled = not idle or not self.references
        self.finder_dir_btn.disabled = not idle
        self.recursive_switch.disabled = not idle
        self.skip_app_switch.disabled = not idle
        self.mode_group.disabled = not idle
        self.finder_start_btn.disabled = not idle or not self.references or self.finder_dir is None
        self.finder_stop_btn.visible = self._finding
        self.finder_stop_btn.disabled = self.finder_stop.is_set()
        self.export_btn.disabled = not idle or not self.finder_matches

    def _render_refs(self) -> None:
        self.ref_row.controls = []
        for i, ref in enumerate(self.references):
            self.ref_row.controls.append(
                ft.Stack(
                    width=72, height=72,
                    controls=[
                        _thumb(ref.thumbnail, 72),
                        ft.Container(
                            right=0, top=0,
                            content=ft.IconButton(
                                icon=ft.Icons.CLOSE, icon_size=14, tooltip="Remove",
                                on_click=lambda e, k=i: self._on_remove_ref(k),
                            ),
                        ),
                    ],
                )
            )

    async def _on_add_refs(self, e) -> None:
        if self.busy:
            return
        files = await self.ref_picker.pick_files(
            dialog_title="Select reference photos of the person",
            file_type=ft.FilePickerFileType.CUSTOM,
            allowed_extensions=sorted(ext.lstrip(".") for ext in indexer.IMAGE_EXTENSIONS),
            allow_multiple=True,
        )
        paths = [Path(f.path) for f in files or [] if f.path]
        if not paths:
            return
        self._set_busy(True)
        self.finder_status.value = "Reading reference photos..."
        self.page.run_thread(self._load_refs_worker, paths)

    def _load_refs_worker(self, paths: list[Path]) -> None:
        problems = []
        try:
            for p in paths:
                try:
                    self.references.append(finder.load_reference(p))
                except finder.ReferenceFaceError as ex:
                    problems.append(str(ex))
                except indexer.ImageLoadError as ex:
                    problems.append(f"Could not open {p.name}: {ex}")
            self._render_refs()
            msg = f"{len(self.references)} reference photo(s) ready."
            if problems:
                msg += " " + " ".join(problems)
            self.finder_status.value = msg
        except Exception as ex:  # noqa: BLE001
            self.finder_status.value = f"Could not read references: {type(ex).__name__}: {ex}"
        finally:
            self._set_busy(False)
            self._refresh()

    def _on_remove_ref(self, k: int) -> None:
        if self.busy or k >= len(self.references):
            return
        self.references.pop(k)
        self._render_refs()
        self._sync_finder()

    def _on_clear_refs(self, e) -> None:
        if self.busy:
            return
        self.references.clear()
        self._render_refs()
        self._sync_finder()

    async def _on_choose_finder_dir(self, e) -> None:
        if self.busy:
            return
        path = await self.finder_dir_picker.get_directory_path(dialog_title="Folder to search")
        if path:
            self.finder_dir = Path(path).resolve()
            self.finder_dir_text.value = str(self.finder_dir)
            self._sync_finder()

    def _on_start_finder(self, e) -> None:
        if self.busy or not self.references or self.finder_dir is None:
            return
        if not self.finder_dir.is_dir():
            self.finder_status.value = f"Folder not found: {self.finder_dir}"
            return
        self.finder_stop.clear()
        self.finder_matches = []
        self.finder_grid.controls = []
        self._finding = True
        self._set_busy(True)
        self.finder_status.value = "Starting..."
        self.page.run_thread(
            self._finder_worker, self.finder_dir, list(self.references), self.threshold,
            self.mode_group.value or finder.MODE_ALL, bool(self.recursive_switch.value),
            bool(self.skip_app_switch.value),
        )

    def _on_stop_finder(self, e) -> None:
        self.finder_stop.set()
        self.finder_stop_btn.disabled = True

    def _finder_tile(self, m: finder.FinderMatch) -> ft.Container:
        people = "alone" if m.people == 1 else f"with {m.people - 1} other(s)"
        image = (ft.Image(src=m.thumbnail, fit=ft.BoxFit.COVER, border_radius=8, expand=True)
                 if m.thumbnail else ft.Container(expand=True, content=ft.Icon(ft.Icons.IMAGE, color=MUTED)))
        return ft.Container(
            bgcolor=ITEM_BG,
            border_radius=10,
            padding=8,
            tooltip=str(m.path),
            on_click=lambda e, p=m.path: self._open_folder(str(p), self.finder_status),
            content=ft.Column(
                expand=True,
                spacing=4,
                controls=[
                    image,
                    ft.Text(m.path.name, size=12, max_lines=1, overflow=ft.TextOverflow.ELLIPSIS),
                    ft.Text(f"{m.similarity:.0f}% · {people}", size=11, color=MUTED),
                ],
            ),
        )

    def _finder_worker(self, root: Path, refs, threshold: float, mode: str,
                       recursive: bool, skip_app: bool) -> None:
        def on_match(m: finder.FinderMatch) -> None:
            self.finder_matches.append(m)
            self.finder_grid.controls.append(self._finder_tile(m))
            self._refresh_throttled()

        def on_progress(n: int, msg: str) -> None:
            self.finder_status.value = f"[{n} scanned · {len(self.finder_matches)} found] {msg}"
            self._refresh_throttled()

        try:
            s = finder.find(root, refs, threshold, mode, recursive, skip_app,
                            on_match=on_match, on_progress=on_progress, stop_event=self.finder_stop)
            prefix = "Stopped." if s.stopped else "Done."
            extra = f" {s.unreadable} unreadable file(s) skipped." if s.unreadable else ""
            self.finder_status.value = (
                f"{prefix} {s.matched} matching photo(s) out of {s.scanned} scanned "
                f"(threshold {threshold:.2f}).{extra} Click a photo to open it."
            )
        except Exception as ex:  # noqa: BLE001
            self.finder_status.value = f"Search failed: {type(ex).__name__}: {ex}"
        finally:
            self._finding = False
            self.finder_stop.clear()
            self._set_busy(False)
            self._refresh()

    async def _on_export(self, e) -> None:
        if self.busy or not self.finder_matches:
            return
        path = await self.export_picker.get_directory_path(dialog_title="Copy matching photos to")
        if not path:
            return
        self._set_busy(True)
        self.finder_status.value = f"Copying {len(self.finder_matches)} photo(s)..."
        self.page.run_thread(self._export_worker, [m.path for m in self.finder_matches], Path(path))

    def _export_worker(self, paths: list[Path], dest: Path) -> None:
        try:
            copied, errors = finder.copy_matches(paths, dest)
            msg = f"Copied {copied} photo(s) to {dest}."
            if errors:
                msg += f" {len(errors)} failed: " + "; ".join(errors[:3])
            self.finder_status.value = msg
        except Exception as ex:  # noqa: BLE001
            self.finder_status.value = f"Copy failed: {type(ex).__name__}: {ex}"
        finally:
            self._set_busy(False)
            self._refresh()

    # ------------------------------------------------------------------
    # Tab 4: People (tag / name folders)
    # ------------------------------------------------------------------
    def _build_people_tab(self) -> None:
        self.people_status = ft.Text(
            "Give a person a name to rename their folder. Leave the name empty to go back "
            "to the generated name.",
            size=13,
            color=MUTED,
        )
        self.people_refresh_btn = ft.IconButton(
            icon=ft.Icons.REFRESH, tooltip="Reload", on_click=lambda e: self._load_people()
        )
        self.people_list = ft.ListView(expand=True, spacing=10)
        self.people_view = ft.Container(
            padding=ft.Padding.only(top=PAD),
            content=_card(
                ft.Column(
                    expand=True,
                    spacing=12,
                    controls=[
                        ft.Row(
                            vertical_alignment=ft.CrossAxisAlignment.CENTER,
                            controls=[ft.Container(self.people_status, expand=True), self.people_refresh_btn],
                        ),
                        self.people_list,
                    ],
                ),
                expand=True,
            ),
        )

    def _load_people(self, refresh: bool = True) -> None:
        """Rebuild the People list. Called from the loop or from a worker."""
        self._tag_buttons = []
        self.people_list.controls.clear()
        if self.parent is None:
            return
        try:
            people = indexer.list_people(self.parent)
        except Exception as ex:  # noqa: BLE001
            self.people_status.value = f"Could not read the index: {ex}"
            people = []
        if not people:
            self.people_list.controls.append(
                ft.Text("No people indexed yet. Run 'Start Indexing Folder' first.", size=13, color=MUTED)
            )
        for p in people:
            self.people_list.controls.append(self._person_row(p))
        self._sync_enabled()
        if refresh and self.page is not None:
            self._refresh()

    def _person_row(self, p: db.PersonInfo) -> ft.Container:
        c = p.cluster
        name_field = ft.TextField(
            value=c.folder_name if c.is_tagged else "",
            hint_text=f"Name for {c.auto_name}",
            dense=True,
            width=240,
            max_length=indexer.MAX_TAG_LENGTH,
        )
        save_btn = ft.FilledButton(content="Save Name", icon=ft.Icons.CHECK)
        save_btn.on_click = lambda e, cid=c.id, f=name_field: self._on_save_tag(cid, f)
        name_field.on_submit = lambda e, cid=c.id, f=name_field: self._on_save_tag(cid, f)
        self._tag_buttons.append(save_btn)
        folder = str(self.parent / c.folder_path) if self.parent else c.folder_path
        subtitle = f"{p.photos} photo(s)"
        if c.is_tagged:
            subtitle = f"{c.auto_name}  ·  " + subtitle
        return ft.Container(
            bgcolor=ITEM_BG,
            border_radius=10,
            padding=12,
            content=ft.Row(
                vertical_alignment=ft.CrossAxisAlignment.CENTER,
                controls=[
                    _thumb(p.thumbnail, 64),
                    ft.Column(
                        expand=True,
                        spacing=2,
                        controls=[
                            ft.Text(c.folder_name, size=15, weight=ft.FontWeight.W_600),
                            ft.Text(subtitle, size=12, color=MUTED),
                            ft.Text(folder, size=12, selectable=True),
                        ],
                    ),
                    name_field,
                    save_btn,
                    ft.IconButton(
                        icon=ft.Icons.FOLDER_OPEN,
                        tooltip="Open Folder",
                        on_click=lambda e, path=folder: self._open_folder(path, self.people_status),
                    ),
                ],
            ),
        )

    def _on_save_tag(self, cluster_id: int, field: ft.TextField) -> None:
        if self.busy or self.parent is None:
            return
        self._set_busy(True)
        self.people_status.value = "Renaming..."
        self.page.run_thread(self._tag_worker, self.parent, cluster_id, field.value or "")

    def _tag_worker(self, parent: Path, cluster_id: int, name: str) -> None:
        try:
            cluster, warnings = indexer.tag_person(parent, cluster_id, name)
            msg = f"Saved: {cluster.auto_name} is now '{cluster.folder_name}'."
            if warnings:
                msg += " " + " ".join(warnings)
            self.people_status.value = msg
        except indexer.TagError as ex:
            self.people_status.value = str(ex)
        except OSError as ex:
            self.people_status.value = (
                f"Could not rename the folder (is it open in another program?): {ex}"
            )
        except Exception as ex:  # noqa: BLE001
            self.people_status.value = f"Rename failed: {type(ex).__name__}: {ex}"
        finally:
            self._set_busy(False)
            self._load_people(refresh=False)
            self._refresh_header()
            self._refresh()
