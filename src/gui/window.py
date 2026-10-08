"""PySide6 browser for one CZI folder, its metadata, and its layer-0 chunks."""

import os

from PySide6.QtCore import Qt, Signal
from PySide6.QtGui import QBrush, QColor, QImage, QPen, QPixmap
from PySide6.QtWidgets import (
    QApplication,
    QFileDialog,
    QGraphicsScene,
    QGraphicsView,
    QHBoxLayout,
    QLabel,
    QListWidget,
    QListWidgetItem,
    QMainWindow,
    QMessageBox,
    QPushButton,
    QSplitter,
    QVBoxLayout,
    QWidget,
)

from gui.clicks import (
    clear_chunk_clicks,
    clear_file_clicks,
    clicks_for_chunk,
    clicks_path,
    index_of_click_at,
    load_clicks,
    record_click,
    save_clicks,
)
from gui.progress import (
    forward_progress,
    load_progress,
    new_progress,
    progress_path,
    resume_chunk_index,
    save_progress,
)
from gui.tile_errors import (
    load_tile_errors,
    record_tile_error,
    save_tile_errors,
    tile_errors_path,
)
from utils import (
    _pixel_type_for_plane,
    create_directories_for_results,
    default_czi_plane,
    get_and_save_metadata,
    image_for_display,
    inspect_input_data_directory,
    is_background_image,
    next_content_index,
    plan_czi_chunks,
    read_czi_region,
)


DIVISION = "stride"
DOT_RADIUS = 8


class ChunkView(QGraphicsView):
    """A fitted chunk image. Clicks are reported in that image's pixel space."""

    clicked = Signal(float, float)
    remove_clicked = Signal(float, float)

    def __init__(self, parent=None):
        super().__init__(parent)
        self.setScene(QGraphicsScene(self))
        self._pixmap_item = None
        self.setHorizontalScrollBarPolicy(Qt.ScrollBarPolicy.ScrollBarAlwaysOff)
        self.setVerticalScrollBarPolicy(Qt.ScrollBarPolicy.ScrollBarAlwaysOff)
        self.setBackgroundBrush(QBrush(QColor(30, 30, 30)))
        self.setAlignment(Qt.AlignmentFlag.AlignCenter)
        self.setContextMenuPolicy(Qt.ContextMenuPolicy.NoContextMenu)

    def show_array(self, array) -> None:
        image = qimage_from_array(array)
        self.scene().clear()
        self._pixmap_item = self.scene().addPixmap(QPixmap.fromImage(image))
        self._lock_scene_to_image()
        self._fit()

    def clear_image(self) -> None:
        self.scene().clear()
        self._pixmap_item = None

    def add_dot(self, chunk_x: int, chunk_y: int) -> None:
        """Draw a dot on the registered pixel. The underlying image is unchanged."""
        if self._pixmap_item is None:
            return
        self._place_dot(chunk_x, chunk_y)
        self._lock_scene_to_image()

    def set_dots(self, points) -> None:
        """Replace every dot. The underlying image is unchanged."""
        if self._pixmap_item is None:
            return
        for item in list(self.scene().items()):
            if item is not self._pixmap_item:
                self.scene().removeItem(item)
        for chunk_x, chunk_y in points:
            self._place_dot(chunk_x, chunk_y)
        self._lock_scene_to_image()

    def _place_dot(self, chunk_x: int, chunk_y: int) -> None:
        center_x = chunk_x + 0.5
        center_y = chunk_y + 0.5
        color = QColor(220, 30, 30)
        self.scene().addEllipse(
            center_x - DOT_RADIUS,
            center_y - DOT_RADIUS,
            DOT_RADIUS * 2,
            DOT_RADIUS * 2,
            QPen(color),
            QBrush(color),
        )

    def resizeEvent(self, event) -> None:
        super().resizeEvent(event)
        self._fit()

    def mousePressEvent(self, event) -> None:
        button = event.button()
        if self._pixmap_item is not None and button in (
            Qt.MouseButton.LeftButton,
            Qt.MouseButton.RightButton,
        ):
            scene_pos = self.mapToScene(event.position().toPoint())
            local = self._pixmap_item.mapFromScene(scene_pos)
            if button == Qt.MouseButton.LeftButton:
                self.clicked.emit(local.x(), local.y())
            else:
                self.remove_clicked.emit(local.x(), local.y())
        super().mousePressEvent(event)

    def _lock_scene_to_image(self) -> None:
        self.scene().setSceneRect(self._pixmap_item.boundingRect())

    def _fit(self) -> None:
        if self._pixmap_item is not None and self.width() > 0 and self.height() > 0:
            self.fitInView(self._pixmap_item, Qt.AspectRatioMode.KeepAspectRatio)


class MainWindow(QMainWindow):
    def __init__(self, results_dir: str = "results"):
        super().__init__()
        self._results_dir = os.path.abspath(results_dir)
        self._data_dir = ""
        self._output_dir = None
        self._chunks = []
        self._chunk_index = 0
        self._clicks = None
        self._tile_errors = None
        self._progress = None
        self._plane = None
        self._pixel_type = None
        self._czi_context = None
        self._czidoc = None
        self._loading = False

        self.setWindowTitle("Adipose analysis")
        self.resize(1200, 800)

        self._folder_button = QPushButton("Select data folder")
        self._folder_button.clicked.connect(self._choose_folder)
        self._folder_label = QLabel("No folder selected")
        self._folder_label.setTextInteractionFlags(Qt.TextInteractionFlag.TextSelectableByMouse)
        self._error_count = QLabel("Errors: 0")
        self._error_count.setAlignment(Qt.AlignmentFlag.AlignRight | Qt.AlignmentFlag.AlignVCenter)
        self._click_count = QLabel("Clicks: 0")
        self._click_count.setAlignment(Qt.AlignmentFlag.AlignRight | Qt.AlignmentFlag.AlignVCenter)

        self._results_button = QPushButton("Select results folder")
        self._results_button.clicked.connect(self._choose_results_folder)
        self._results_label = QLabel(self._results_dir)
        self._results_label.setTextInteractionFlags(Qt.TextInteractionFlag.TextSelectableByMouse)

        self._file_list = QListWidget()
        self._file_list.currentItemChanged.connect(self._on_file_selected)

        self._chunk_label = QLabel("")
        self._view = ChunkView()
        self._view.clicked.connect(self._on_image_click)
        self._view.remove_clicked.connect(self._on_image_remove)

        self._previous = QPushButton("Previous")
        self._previous.clicked.connect(self._show_previous)
        self._next = QPushButton("Next")
        self._next.clicked.connect(self._show_next)
        self._position = QLabel("")
        self._position.setAlignment(Qt.AlignmentFlag.AlignCenter)
        self._clear_tile = QPushButton("Clear tile points")
        self._clear_tile.clicked.connect(self._clear_tile_points)
        self._save_progress = QPushButton("Save progress")
        self._save_progress.clicked.connect(self._save_progress_location)
        self._clear_file = QPushButton("Clear file points")
        self._clear_file.clicked.connect(self._clear_file_points)
        self._set_navigation_enabled(False)
        self._set_point_actions_enabled(False)

        folder_row = QHBoxLayout()
        folder_row.addWidget(self._folder_button)
        folder_row.addWidget(self._folder_label, stretch=1)
        folder_row.addWidget(self._error_count)
        folder_row.addWidget(self._click_count)

        results_row = QHBoxLayout()
        results_row.addWidget(self._results_button)
        results_row.addWidget(self._results_label, stretch=1)

        view_column = QWidget()
        view_layout = QVBoxLayout(view_column)
        view_layout.setContentsMargins(0, 0, 0, 0)
        view_layout.addWidget(self._chunk_label)
        view_layout.addWidget(self._view, stretch=1)

        splitter = QSplitter()
        splitter.addWidget(self._file_list)
        splitter.addWidget(view_column)
        splitter.setStretchFactor(1, 1)
        self._file_list.setMinimumWidth(220)

        nav_row = QHBoxLayout()
        nav_row.addWidget(self._previous)
        nav_row.addWidget(self._position, stretch=1)
        nav_row.addWidget(self._next)

        point_row = QHBoxLayout()
        point_row.addWidget(self._clear_tile)
        point_row.addStretch(1)
        point_row.addWidget(self._save_progress)
        point_row.addStretch(1)
        point_row.addWidget(self._clear_file)

        central = QWidget()
        layout = QVBoxLayout(central)
        layout.addLayout(folder_row)
        layout.addLayout(results_row)
        layout.addWidget(splitter, stretch=1)
        layout.addLayout(nav_row)
        layout.addLayout(point_row)
        self.setCentralWidget(central)

    def closeEvent(self, event) -> None:
        self._close_czi()
        super().closeEvent(event)

    def _choose_folder(self) -> None:
        folder = QFileDialog.getExistingDirectory(self, "Select CZI folder", self._data_dir)
        if not folder:
            return
        self._data_dir = folder
        self._folder_label.setText(folder)
        count, paths = inspect_input_data_directory(folder, ".czi")
        self._file_list.blockSignals(True)
        self._file_list.clear()
        for path in sorted(paths, key=lambda item: os.path.basename(item).lower()):
            listed = QListWidgetItem(os.path.basename(path))
            listed.setData(Qt.ItemDataRole.UserRole, os.path.abspath(path))
            self._file_list.addItem(listed)
        self._file_list.blockSignals(False)
        self._close_czi()
        self._reset_viewer()
        noun = "file" if count == 1 else "files"
        self.statusBar().showMessage(f"{count} CZI {noun}")

    def _choose_results_folder(self) -> None:
        start = self._results_dir if os.path.isdir(self._results_dir) else os.getcwd()
        folder = QFileDialog.getExistingDirectory(self, "Select results folder", start)
        if not folder:
            return
        folder = os.path.abspath(folder)
        if folder == self._results_dir:
            return
        self._results_dir = folder
        self._results_label.setText(folder)
        current = self._file_list.currentItem()
        if current is not None:
            self._open_file(current.data(Qt.ItemDataRole.UserRole))
            return
        self.statusBar().showMessage(folder)

    def _on_file_selected(self, current, _previous) -> None:
        if self._loading or current is None:
            return
        self._open_file(current.data(Qt.ItemDataRole.UserRole))

    def _open_file(self, path: str) -> None:
        self._loading = True
        self._close_czi()
        self._reset_viewer()
        self._folder_button.setEnabled(False)
        self._results_button.setEnabled(False)
        self._file_list.setEnabled(False)
        QApplication.setOverrideCursor(Qt.CursorShape.WaitCursor)
        error = None
        try:
            QApplication.processEvents()
            output_dir = create_directories_for_results(self._results_dir, [path])[0]
            metadata = get_and_save_metadata(path, output_dir)
            chunks = plan_czi_chunks(metadata, division=DIVISION)
            clicks = load_clicks(clicks_path(output_dir), path)
            tile_errors = load_tile_errors(tile_errors_path(output_dir), path)
            progress = load_progress(progress_path(output_dir), path)
            plane = default_czi_plane(metadata)
            pixel_type = _pixel_type_for_plane(metadata, plane)
        except Exception as exc:
            error = exc
        finally:
            QApplication.restoreOverrideCursor()
            self._folder_button.setEnabled(True)
            self._results_button.setEnabled(True)
            self._file_list.setEnabled(True)
            self._loading = False
        if error is not None:
            QMessageBox.critical(self, "Could not read CZI", str(error))
            return

        self._output_dir = output_dir
        self._chunks = chunks
        self._clicks = clicks
        self._tile_errors = tile_errors
        self._progress = progress
        self._plane = plane
        self._pixel_type = pixel_type
        self._refresh_click_count()
        self._refresh_error_count()
        try:
            self._open_reader(path)
            resume = resume_chunk_index(chunks, clicks, progress)
            if resume is None:
                found = self._advance(-1, 1)
            else:
                found = self._show_saved_tile(resume)
            if not found:
                self.statusBar().showMessage(output_dir)
                return
        except Exception as exc:
            self._close_czi()
            self._reset_viewer()
            QMessageBox.critical(self, "Could not read CZI", str(exc))
            return
        self.statusBar().showMessage(output_dir)

    def _show_previous(self) -> None:
        self._step(-1)

    def _show_next(self) -> None:
        self._step(1)

    def _step(self, delta: int) -> None:
        try:
            found = self._advance(self._chunk_index, delta)
        except Exception as exc:
            QMessageBox.critical(self, "Could not read chunk", str(exc))
            return
        if found:
            return
        if delta > 0:
            self._next.setEnabled(False)
        else:
            self._previous.setEnabled(False)

    def _show_saved_tile(self, index: int) -> bool:
        """Show the saved tile. A tile that fails to load is skipped."""
        self._loading = True
        QApplication.setOverrideCursor(Qt.CursorShape.WaitCursor)
        try:
            array = self._load_chunk(index)
        finally:
            QApplication.restoreOverrideCursor()
            self._loading = False
        if array is not None and self._show_loaded(index, array):
            return True
        return self._advance(index, 1) or self._advance(index, -1)

    def _advance(self, start: int, step: int) -> bool:
        """Show the next tile that loads and is not background."""
        index, array = self._find_content(start, step)
        while index is not None:
            if self._show_loaded(index, array):
                return True
            index, array = self._find_content(index, step)
        return False

    def _show_loaded(self, index: int, array) -> bool:
        try:
            self._show_chunk(array, index)
        except Exception as exc:
            self._log_tile_error(index, exc)
            return False
        return True

    def _find_content(self, start: int, step: int):
        """Read in one direction until a chunk loads and is not background.

        Returns ``(index, array)`` for the chunk already decoded. ``(None, None)``
        means every candidate in that direction is background or failed to load.
        A failed load is logged and skipped.
        """
        cached = {}

        def hidden(index: int) -> bool:
            array = self._load_chunk(index)
            if array is None:
                return True
            try:
                background = is_background_image(array)
            except Exception as exc:
                self._log_tile_error(index, exc)
                return True
            if not background:
                cached["array"] = array
            return background

        self._loading = True
        QApplication.setOverrideCursor(Qt.CursorShape.WaitCursor)
        try:
            index = next_content_index(len(self._chunks), start, step, hidden)
        finally:
            QApplication.restoreOverrideCursor()
            self._loading = False
        if index is None:
            return None, None
        return index, cached["array"]

    def _load_chunk(self, index: int):
        """Decode one tile. A failure is logged and reported as no array."""
        try:
            return self._read_chunk(index)
        except Exception as exc:
            self._log_tile_error(index, exc)
            return None

    def _read_chunk(self, index: int):
        return read_czi_region(self._czidoc, self._chunks[index]["roi"], self._plane)

    def _log_tile_error(self, index: int, exc: Exception) -> None:
        if self._tile_errors is None or self._output_dir is None:
            return
        record_tile_error(self._tile_errors, self._chunks[index], exc)
        save_tile_errors(tile_errors_path(self._output_dir), self._tile_errors)
        self._refresh_error_count()

    def _save_progress_location(self) -> None:
        if not self._chunks or self._output_dir is None or self._clicks is None:
            return
        chunk = self._chunks[self._chunk_index]
        document = new_progress(self._clicks["source"], chunk)
        save_progress(progress_path(self._output_dir), document)
        self._progress = document
        self.statusBar().showMessage("Progress saved")

    def _on_image_click(self, chunk_x: float, chunk_y: float) -> None:
        if not self._chunks or self._output_dir is None or self._clicks is None:
            return
        chunk = self._chunks[self._chunk_index]
        record = record_click(chunk, chunk_x, chunk_y)
        if record is None:
            return
        updated = forward_progress(
            self._chunks,
            self._clicks,
            self._progress,
            chunk,
            self._clicks["source"],
        )
        self._clicks["clicks"].append(record)
        save_clicks(clicks_path(self._output_dir), self._clicks)
        if updated is not None:
            save_progress(progress_path(self._output_dir), updated)
            self._progress = updated
        self._view.add_dot(record["chunk_x"], record["chunk_y"])
        self._refresh_click_count()

    def _on_image_remove(self, chunk_x: float, chunk_y: float) -> None:
        if not self._chunks or self._output_dir is None or self._clicks is None:
            return
        chunk = self._chunks[self._chunk_index]
        index = index_of_click_at(
            self._clicks,
            chunk["index"],
            chunk["division"],
            chunk_x,
            chunk_y,
            DOT_RADIUS,
        )
        if index is None:
            return
        del self._clicks["clicks"][index]
        save_clicks(clicks_path(self._output_dir), self._clicks)
        self._view.set_dots(self._dot_points(chunk))
        self._refresh_click_count()

    def _clear_tile_points(self) -> None:
        if not self._chunks or self._output_dir is None or self._clicks is None:
            return
        chunk = self._chunks[self._chunk_index]
        clear_chunk_clicks(self._clicks, chunk["index"], chunk["division"])
        save_clicks(clicks_path(self._output_dir), self._clicks)
        self._view.set_dots([])
        self._refresh_click_count()

    def _clear_file_points(self) -> None:
        if not self._chunks or self._output_dir is None or self._clicks is None:
            return
        answer = QMessageBox.question(
            self,
            "Clear file points",
            "Clear all points saved for this file?",
            QMessageBox.StandardButton.Yes | QMessageBox.StandardButton.No,
            QMessageBox.StandardButton.No,
        )
        if answer != QMessageBox.StandardButton.Yes:
            return
        clear_file_clicks(self._clicks)
        save_clicks(clicks_path(self._output_dir), self._clicks)
        self._view.set_dots([])
        self._refresh_click_count()

    def _dot_points(self, chunk: dict) -> list[tuple[int, int]]:
        return [
            (click["chunk_x"], click["chunk_y"])
            for click in clicks_for_chunk(self._clicks, chunk["index"], chunk["division"])
        ]

    def _show_chunk(self, array, index: int) -> None:
        total = len(self._chunks)
        if total == 0 or self._czidoc is None:
            self._view.clear_image()
            self._position.setText("")
            self._chunk_label.setText("")
            self._set_navigation_enabled(False)
            self._set_point_actions_enabled(False)
            return

        chunk = self._chunks[index]
        self._view.show_array(image_for_display(array, self._pixel_type))
        self._chunk_index = index
        self._view.set_dots(self._dot_points(chunk))

        roi = chunk["roi"]
        max_row = max(item["row"] for item in self._chunks)
        max_column = max(item["column"] for item in self._chunks)
        self._position.setText(
            f"Row : {chunk['row']}/{max_row}    Column : {chunk['column']}/{max_column}"
        )
        self._chunk_label.setText(
            f"r{chunk['row']} c{chunk['column']}  "
            f"({roi['x']}, {roi['y']}, {roi['width']}x{roi['height']})"
        )
        self._previous.setEnabled(self._chunk_index > 0)
        self._next.setEnabled(self._chunk_index + 1 < total)
        self._set_point_actions_enabled(True)

    def _open_reader(self, path: str) -> None:
        from pylibCZIrw import czi as pyczi

        self._czi_context = pyczi.open_czi(os.fspath(path))
        self._czidoc = self._czi_context.__enter__()

    def _close_czi(self) -> None:
        context = self._czi_context
        self._czi_context = None
        self._czidoc = None
        if context is not None:
            context.__exit__(None, None, None)

    def _reset_viewer(self) -> None:
        self._output_dir = None
        self._chunks = []
        self._chunk_index = 0
        self._clicks = None
        self._tile_errors = None
        self._progress = None
        self._plane = None
        self._pixel_type = None
        self._view.clear_image()
        self._chunk_label.setText("")
        self._position.setText("")
        self._set_navigation_enabled(False)
        self._set_point_actions_enabled(False)
        self._refresh_click_count()
        self._refresh_error_count()

    def _refresh_click_count(self) -> None:
        count = 0 if self._clicks is None else len(self._clicks["clicks"])
        self._click_count.setText(f"Clicks: {count}")

    def _refresh_error_count(self) -> None:
        count = 0 if self._tile_errors is None else len(self._tile_errors["errors"])
        self._error_count.setText(f"Errors: {count}")

    def _set_navigation_enabled(self, enabled: bool) -> None:
        self._previous.setEnabled(enabled)
        self._next.setEnabled(enabled)

    def _set_point_actions_enabled(self, enabled: bool) -> None:
        self._clear_tile.setEnabled(enabled)
        self._save_progress.setEnabled(enabled)
        self._clear_file.setEnabled(enabled)


def qimage_from_array(array):
    """Copy a gray or RGB uint8 array into a ``QImage``."""
    import numpy as np

    array = np.asarray(array)
    if array.ndim == 3 and array.shape[2] == 1:
        array = array[..., 0]
    if array.dtype != np.uint8:
        raise ValueError(f"display array must be uint8, got {array.dtype}")

    if array.ndim == 2:
        array = np.ascontiguousarray(array)
        height, width = array.shape
        image_format = QImage.Format.Format_Grayscale8
    elif array.ndim == 3 and array.shape[2] >= 3:
        array = np.ascontiguousarray(array[..., :3])
        height, width, _ = array.shape
        image_format = QImage.Format.Format_RGB888
    else:
        raise ValueError(f"cannot display array with shape {array.shape}")

    image = QImage(array.data, width, height, int(array.strides[0]), image_format)
    copied = image.copy()
    if copied.isNull():
        raise ValueError(f"could not display array with shape {array.shape}")
    return copied


def main(results_dir: str = "results") -> int:
    app = QApplication.instance() or QApplication([])
    window = MainWindow(results_dir=results_dir)
    window.show()
    return app.exec()
