"""PySide6 browser for one CZI folder, its region overview, and its layer-0 chunks."""

import math
import os

from PySide6.QtCore import QPointF, QRect, QSize, Qt, QTimer, Signal
from PySide6.QtGui import QBrush, QColor, QImage, QPainter, QPen, QPixmap, QPolygonF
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
    QSlider,
    QSplitter,
    QStyle,
    QStyledItemDelegate,
    QStyleOptionViewItem,
    QVBoxLayout,
    QWidget,
)

from gui.adjust import adjust_display
from gui.blocks import (
    block_anchor,
    block_bounds,
    block_containing,
    block_key,
    block_list_index,
    block_neighborhood,
    chunk_local_point,
    compose_block,
    group_blocks,
    pasted_members,
)
from gui.clicks import (
    clear_chunk_clicks,
    clear_file_clicks,
    clicks_for_chunk,
    clicks_path,
    load_clicks,
    record_click,
    save_clicks,
)
from gui.file_progress import file_progress, place_from_chunks, place_percent
from gui.minimap import chunk_at_point, overview_crop
from gui.progress import (
    forward_progress,
    load_progress,
    new_progress,
    progress_path,
    reconcile_progress,
    resume_chunk_index,
    save_progress,
)
from gui.region import (
    index_of_point_near,
    load_region,
    new_region,
    region_path,
    roi_intersects_polygon,
    save_region,
)
from gui.tile_errors import (
    load_tile_errors,
    record_tile_error,
    save_tile_errors,
    tile_errors_path,
)
from utils import (
    _pixel_type_for_plane,
    choose_overview_zoom,
    create_directories_for_results,
    default_czi_plane,
    get_and_save_metadata,
    get_czi_layer0_bounds,
    image_for_display,
    inspect_input_data_directory,
    is_background_image,
    layer0_point_to_overview,
    next_content_index,
    overview_point_to_layer0,
    plan_czi_chunks,
    read_czi_region,
)


DIVISION = "stride"
DOT_RADIUS = 8
CLICK_RADIUS = 12
REMOVE_SCREEN_RADIUS = 20
DOT_COLOR = QColor(220, 30, 30)
CLICK_OVERVIEW_RADIUS = 3
PROGRESS_ROLE = Qt.ItemDataRole.UserRole + 1
BAR_HEIGHT = 6
BAR_GAP = 4
BAR_COLOR = QColor(36, 120, 190)
REGION_FILL = QColor(36, 120, 190, 80)
REGION_EDGE = QColor(20, 90, 160)
MINIMAP_SIDE = 220
MINIMAP_EDGE = QColor(30, 30, 30)
ADJUST_DELAY_MS = 40


class ChunkView(QGraphicsView):
    """A fitted image. Clicks are reported in that image's pixel space."""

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
        self._place_dot(chunk_x + 0.5, chunk_y + 0.5, CLICK_RADIUS)
        self._lock_scene_to_image()

    def set_dots(self, points) -> None:
        """Replace every dot. The underlying image is unchanged."""
        centers = [(chunk_x + 0.5, chunk_y + 0.5) for chunk_x, chunk_y in points]
        self._replace_overlay(centers, None, dot_radius=CLICK_RADIUS)

    def set_region_overlay(self, points, polygon, click_points=None) -> None:
        """Draw saved clicks, region vertices, and, once there are three, the polygon."""
        self._replace_overlay(points, polygon, click_points)

    def set_minimap_overlay(self, rects, current_rects, crosses) -> None:
        """Draw neighbor tiles, the current block, and click crosses.

        Rectangles and crosses are in this image's pixel space. Each rectangle
        in ``current_rects`` is drawn over the thinner neighbor rectangles.
        """
        if self._pixmap_item is None:
            return
        for item in list(self.scene().items()):
            if item is not self._pixmap_item:
                self.scene().removeItem(item)
        for rect in rects:
            self._place_tile_rect(rect, current=False)
        for rect in current_rects:
            self._place_tile_rect(rect, current=True)
        for center_x, center_y in crosses:
            self._place_cross(center_x, center_y)
        self._lock_scene_to_image()

    def _replace_overlay(self, points, polygon, click_points=None, dot_radius=DOT_RADIUS) -> None:
        if self._pixmap_item is None:
            return
        for item in list(self.scene().items()):
            if item is not self._pixmap_item:
                self.scene().removeItem(item)
        if polygon is not None and len(polygon) >= 3:
            self._place_polygon(polygon)
        for center_x, center_y in click_points or []:
            self._place_cross(center_x, center_y)
        for center_x, center_y in points:
            self._place_dot(center_x, center_y, dot_radius)
        self._lock_scene_to_image()

    def _place_polygon(self, points) -> None:
        polygon = QPolygonF([QPointF(float(x), float(y)) for x, y in points])
        pen = QPen(REGION_EDGE)
        pen.setWidthF(2)
        pen.setCosmetic(True)
        self.scene().addPolygon(polygon, pen, QBrush(REGION_FILL))

    def _place_dot(self, center_x: float, center_y: float, radius: float = DOT_RADIUS) -> None:
        self.scene().addEllipse(
            center_x - radius,
            center_y - radius,
            radius * 2,
            radius * 2,
            QPen(DOT_COLOR),
            QBrush(DOT_COLOR),
        )

    def _place_tile_rect(self, rect, current: bool) -> None:
        left, top, width, height = rect
        if width <= 0 or height <= 0:
            return
        pen = QPen(REGION_EDGE if current else MINIMAP_EDGE)
        pen.setWidthF(2.5 if current else 1)
        pen.setCosmetic(True)
        self.scene().addRect(left, top, width, height, pen, QBrush(Qt.BrushStyle.NoBrush))

    def _place_cross(self, center_x: float, center_y: float) -> None:
        """A red X centered on one saved click, smaller than a region vertex."""
        pen = QPen(DOT_COLOR)
        pen.setWidthF(1.5)
        pen.setCapStyle(Qt.PenCapStyle.FlatCap)
        radius = CLICK_OVERVIEW_RADIUS
        self.scene().addLine(
            center_x - radius, center_y - radius, center_x + radius, center_y + radius, pen
        )
        self.scene().addLine(
            center_x - radius, center_y + radius, center_x + radius, center_y - radius, pen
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

    def image_length(self, screen_pixels: float) -> float:
        """Image pixels covered by a distance measured on screen."""
        scale = abs(self.transform().m11())
        if scale <= 0:
            return float(screen_pixels)
        return float(screen_pixels) / scale


class FileProgressDelegate(QStyledItemDelegate):
    """Filename with a bar for how far the saved place is through that file."""

    def paint(self, painter, option, index) -> None:
        styled = QStyleOptionViewItem(option)
        self.initStyleOption(styled, index)
        styled.text = ""
        widget = styled.widget
        style = widget.style() if widget is not None else QApplication.style()
        style.drawControl(QStyle.ControlElement.CE_ItemViewItem, styled, painter, widget)

        rect = styled.rect.adjusted(6, 3, -6, -3)
        bar_rect = QRect(rect.left(), rect.bottom() - BAR_HEIGHT + 1, rect.width(), BAR_HEIGHT)
        text_rect = QRect(rect.left(), rect.top(), rect.width(), styled.fontMetrics.height())
        fraction = index.data(PROGRESS_ROLE)
        percent = "" if fraction is None else place_percent(float(fraction))
        percent_width = styled.fontMetrics.horizontalAdvance(percent) + 8 if percent else 0
        name_width = max(0, text_rect.width() - percent_width)
        name = styled.fontMetrics.elidedText(
            str(index.data(Qt.ItemDataRole.DisplayRole) or ""),
            Qt.TextElideMode.ElideRight,
            name_width,
        )

        selected = bool(styled.state & QStyle.StateFlag.State_Selected)
        text_role = (
            styled.palette.ColorRole.HighlightedText
            if selected
            else styled.palette.ColorRole.Text
        )
        painter.save()
        painter.setPen(styled.palette.color(text_role))
        painter.drawText(
            QRect(text_rect.left(), text_rect.top(), name_width, text_rect.height()),
            Qt.AlignmentFlag.AlignVCenter | Qt.AlignmentFlag.AlignLeft,
            name,
        )
        if percent:
            painter.drawText(
                QRect(text_rect.right() - percent_width + 1, text_rect.top(), percent_width, text_rect.height()),
                Qt.AlignmentFlag.AlignVCenter | Qt.AlignmentFlag.AlignRight,
                percent,
            )
        self._paint_bar(painter, bar_rect, None if fraction is None else float(fraction), selected)
        painter.restore()

    def _paint_bar(self, painter: QPainter, rect: QRect, fraction: float | None, selected: bool) -> None:
        painter.setRenderHint(QPainter.RenderHint.Antialiasing, True)
        painter.setPen(Qt.PenStyle.NoPen)
        if selected:
            track = QColor(255, 255, 255, 70)
            fill = QColor(255, 255, 255)
        else:
            track = QColor(210, 210, 210)
            fill = BAR_COLOR
        painter.setBrush(track)
        painter.drawRoundedRect(rect, 2, 2)
        if fraction is None or fraction <= 0:
            return
        width = min(rect.width(), max(3, round(rect.width() * min(fraction, 1.0))))
        painter.setBrush(fill)
        painter.drawRoundedRect(QRect(rect.left(), rect.top(), width, rect.height()), 2, 2)

    def sizeHint(self, option, index) -> QSize:
        height = option.fontMetrics.height() + BAR_GAP + BAR_HEIGHT + 6
        return QSize(220, height)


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
        self._mode = None
        self._source = None
        self._bounds = None
        self._overview_zoom = None
        self._overview_size = None
        self._overview_image = None
        self._minimap_crop = None
        self._region_points = []
        self._pasted_chunks = []
        self._block_origin = None
        self._tile_display = None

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
        self._file_delegate = FileProgressDelegate(self._file_list)
        self._file_list.setItemDelegate(self._file_delegate)
        self._file_list.setUniformItemSizes(True)
        self._file_list.currentItemChanged.connect(self._on_file_selected)

        self._chunk_label = QLabel("")
        self._view = ChunkView()
        self._view.clicked.connect(self._on_image_click)
        self._view.remove_clicked.connect(self._on_image_remove)
        self._minimap = ChunkView()
        self._minimap.setFixedSize(MINIMAP_SIDE, MINIMAP_SIDE)
        self._minimap.setVisible(False)
        self._minimap.clicked.connect(self._on_minimap_click)
        self._adjust_panel = self._build_adjust_panel()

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
        self._clear_region_button = QPushButton("Clear region")
        self._clear_region_button.clicked.connect(self._clear_region_points)
        self._approve_button = QPushButton("Approve region")
        self._approve_button.clicked.connect(self._approve_region)
        self._return_button = QPushButton("Return to overview")
        self._return_button.clicked.connect(self._return_to_overview)
        self._return_button.setEnabled(False)
        self._set_navigation_enabled(False)
        self._set_point_actions_enabled(False)
        self._set_region_actions_enabled(False)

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
        image_row = QHBoxLayout()
        image_row.setContentsMargins(0, 0, 0, 0)
        image_row.addWidget(self._view, stretch=1)
        self._side_column = QWidget()
        side_layout = QVBoxLayout(self._side_column)
        side_layout.setContentsMargins(0, 0, 0, 0)
        side_layout.setSpacing(0)
        side_layout.addWidget(self._minimap, alignment=Qt.AlignmentFlag.AlignTop)
        side_layout.addWidget(self._adjust_panel)
        side_layout.addStretch(1)
        image_row.addWidget(self._side_column, alignment=Qt.AlignmentFlag.AlignTop)

        view_layout.addWidget(self._chunk_label)
        view_layout.addLayout(image_row, stretch=1)

        splitter = QSplitter()
        splitter.addWidget(self._file_list)
        splitter.addWidget(view_column)
        splitter.setStretchFactor(1, 1)
        self._file_list.setMinimumWidth(260)

        region_row = QHBoxLayout()
        region_row.addWidget(self._clear_region_button)
        region_row.addStretch(1)
        region_row.addWidget(self._return_button)
        region_row.addWidget(self._approve_button)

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
        layout.addLayout(region_row)
        layout.addLayout(nav_row)
        layout.addLayout(point_row)
        self.setCentralWidget(central)

    def _build_adjust_panel(self) -> QWidget:
        """Color and contrast controls for the tile image, placed under the minimap."""
        panel = QWidget()
        panel.setFixedWidth(MINIMAP_SIDE)
        panel.setVisible(False)
        layout = QVBoxLayout(panel)
        layout.setContentsMargins(0, 8, 0, 0)
        layout.setSpacing(4)

        self._color_readout = QLabel("0")
        self._color_readout.setAlignment(Qt.AlignmentFlag.AlignCenter)
        color_ends = QHBoxLayout()
        color_ends.setContentsMargins(0, 0, 0, 0)
        color_ends.addWidget(QLabel("Blue"))
        color_ends.addStretch(1)
        color_ends.addWidget(QLabel("Brown"))
        self._color_slider = QSlider(Qt.Orientation.Horizontal)
        self._color_slider.setRange(-100, 100)
        self._color_slider.setValue(0)
        self._color_slider.setTickPosition(QSlider.TickPosition.TicksBelow)
        self._color_slider.setTickInterval(100)
        self._color_slider.setToolTip(
            "The middle leaves both colors. Brown filters out blue, and blue filters out brown."
        )

        self._contrast_label = QLabel("Contrast 100%")
        self._contrast_slider = QSlider(Qt.Orientation.Horizontal)
        self._contrast_slider.setRange(0, 200)
        self._contrast_slider.setValue(100)
        self._contrast_slider.setTickPosition(QSlider.TickPosition.TicksBelow)
        self._contrast_slider.setTickInterval(100)
        self._contrast_slider.setToolTip("Contrast of the main image. The middle leaves it unchanged.")

        layout.addWidget(self._color_readout)
        layout.addLayout(color_ends)
        layout.addWidget(self._color_slider)
        layout.addWidget(self._contrast_label)
        layout.addWidget(self._contrast_slider)

        self._color_slider.valueChanged.connect(self._on_adjust_changed)
        self._contrast_slider.valueChanged.connect(self._on_adjust_changed)
        self._adjust_timer = QTimer(self)
        self._adjust_timer.setSingleShot(True)
        self._adjust_timer.timeout.connect(self._apply_pending_adjust)
        return panel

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
        self._set_file_list(paths)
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
        self._refresh_file_list_progress()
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
            bounds = get_czi_layer0_bounds(metadata)
            zoom = choose_overview_zoom(metadata)
            region = load_region(region_path(output_dir), path)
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
        self._source = os.path.abspath(path)
        self._bounds = bounds
        self._overview_zoom = zoom
        self._region_points = [] if region is None else [dict(point) for point in region["points"]]
        self._refresh_click_count()
        self._refresh_error_count()
        try:
            self._open_reader(path)
            self._show_overview_image()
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
        if self._mode != "tiles":
            return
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
        """Show the block containing the saved chunk. A block that fails is skipped."""
        members = block_containing(self._chunks, index)
        if members is None:
            return self._advance(index, 1) or self._advance(index, -1)
        self._loading = True
        QApplication.setOverrideCursor(Qt.CursorShape.WaitCursor)
        try:
            pasted, any_content = self._decode_block(members)
        finally:
            QApplication.restoreOverrideCursor()
            self._loading = False
        anchor = int(block_anchor(members)["index"])
        if any_content and self._present_block(members, pasted):
            return True
        return self._advance(anchor, 1) or self._advance(anchor, -1)

    def _advance(self, start: int, step: int) -> bool:
        """Show the next block that has a cell which loads and is not background."""
        _block_index, pasted, members = self._find_content(start, step)
        while members is not None:
            if self._present_block(members, pasted):
                return True
            anchor = int(block_anchor(members)["index"])
            _block_index, pasted, members = self._find_content(anchor, step)
        return False

    def _present_block(self, members: list[dict], pasted: dict) -> bool:
        try:
            self._show_block(members, pasted)
        except Exception as exc:
            self._log_tile_error(int(block_anchor(members)["index"]), exc)
            return False
        return True

    def _find_content(self, start: int, step: int):
        """Read in one direction until a block has tissue inside the region.

        Cells outside the polygon are skipped before they are decoded. Returns
        ``(block_index, pasted, members)`` for the block already decoded.
        ``(None, None, None)`` means every candidate in that direction is
        outside the region, background, or failed to load. A failed cell is
        logged and left blank. A block is skipped only when none of its
        in-region cells is tissue.
        """
        blocks = group_blocks(self._chunks)
        if start < 0:
            start_block = -1
        else:
            start_block = block_list_index(blocks, start)
            if start_block is None:
                start_block = -1 if step > 0 else len(blocks)
        cached = {}

        def hidden(index: int) -> bool:
            pasted, any_content = self._decode_block(blocks[index])
            if not any_content:
                return True
            cached["pasted"] = pasted
            cached["members"] = blocks[index]
            return False

        self._loading = True
        QApplication.setOverrideCursor(Qt.CursorShape.WaitCursor)
        try:
            index = next_content_index(len(blocks), start_block, step, hidden)
        finally:
            QApplication.restoreOverrideCursor()
            self._loading = False
        if index is None:
            return None, None, None
        return index, cached["pasted"], cached["members"]

    def _decode_block(self, members: list[dict]) -> tuple[dict, bool]:
        """Load the in-region cells of one block.

        The dict maps a chunk index to its array, including background.
        The flag is true when at least one of those cells is tissue.
        """
        pasted = {}
        any_content = False
        for chunk in members:
            index = int(chunk["index"])
            if not self._chunk_in_region(index):
                continue
            array = self._load_chunk(index)
            if array is None:
                continue
            try:
                background = is_background_image(array)
            except Exception as exc:
                self._log_tile_error(index, exc)
                continue
            pasted[index] = array
            if not background:
                any_content = True
        return pasted, any_content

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
        if self._mode != "tiles" or not self._chunks or self._output_dir is None or self._clicks is None:
            return
        members = block_containing(self._chunks, self._chunk_index)
        if not members:
            return
        chunk = block_anchor(members)
        document = new_progress(self._clicks["source"], chunk)
        save_progress(progress_path(self._output_dir), document)
        self._progress = document
        self._refresh_open_file_progress()
        self.statusBar().showMessage("Progress saved")

    def _on_image_click(self, composite_x: float, composite_y: float) -> None:
        if self._mode == "overview":
            self._add_region_point(composite_x, composite_y)
            return
        if self._mode != "tiles" or not self._chunks or self._output_dir is None or self._clicks is None:
            return
        hit = self._hit_chunk(composite_x, composite_y)
        if hit is None:
            return
        chunk, local_x, local_y = hit
        record = record_click(chunk, local_x, local_y)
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
        dot_x, dot_y = self._composite_pixel(chunk, record["chunk_x"], record["chunk_y"])
        self._view.add_dot(dot_x, dot_y)
        self._refresh_click_count()
        self._refresh_open_file_progress()
        self._refresh_minimap()

    def _on_image_remove(self, composite_x: float, composite_y: float) -> None:
        if self._mode == "overview":
            self._remove_region_point(composite_x, composite_y)
            return
        if self._mode != "tiles" or not self._chunks or self._output_dir is None or self._clicks is None:
            return
        index = self._index_of_dot_near(
            composite_x,
            composite_y,
            self._dot_remove_radius(),
        )
        if index is None:
            return
        chunk_index = int(self._clicks["clicks"][index]["chunk_index"])
        del self._clicks["clicks"][index]
        save_clicks(clicks_path(self._output_dir), self._clicks)
        self._view.set_dots(self._block_dot_points())
        self._refresh_click_count()
        self._reconcile_saved_progress(chunk_index)
        self._refresh_minimap()

    def _dot_remove_radius(self) -> float:
        """Removal reach in image pixels.

        The target stays about ``REMOVE_SCREEN_RADIUS`` pixels on screen, and
        never shrinks inside the drawn dot.
        """
        return max(float(CLICK_RADIUS), self._view.image_length(REMOVE_SCREEN_RADIUS))

    def _index_of_dot_near(self, composite_x: float, composite_y: float, radius: float) -> int | None:
        """Nearest saved click within ``radius`` of a composite point, or None.

        Dots on every pasted chunk are eligible, so a click near a tile edge
        can still reach a dot on the neighbor. Equal distances keep the later click.
        """
        if self._clicks is None or self._block_origin is None:
            return None
        point_x = float(composite_x)
        point_y = float(composite_y)
        reach = float(radius)
        if (
            not math.isfinite(point_x)
            or not math.isfinite(point_y)
            or not math.isfinite(reach)
            or reach < 0
        ):
            return None
        origin_x, origin_y = self._block_origin
        pasted = {
            (int(chunk["index"]), chunk["division"]): chunk for chunk in self._pasted_chunks
        }
        best_index = None
        best_rank = None
        reach_squared = reach * reach
        for index, click in enumerate(self._clicks["clicks"]):
            chunk = pasted.get((int(click.get("chunk_index", -1)), click.get("division")))
            if chunk is None:
                continue
            center_x = int(chunk["roi"]["x"]) - origin_x + float(click["chunk_x"]) + 0.5
            center_y = int(chunk["roi"]["y"]) - origin_y + float(click["chunk_y"]) + 0.5
            dx = point_x - center_x
            dy = point_y - center_y
            distance = dx * dx + dy * dy
            if distance > reach_squared:
                continue
            rank = (distance, -index)
            if best_rank is None or rank < best_rank:
                best_rank = rank
                best_index = index
        return best_index

    def _clear_tile_points(self) -> None:
        if self._mode != "tiles" or not self._chunks or self._output_dir is None or self._clicks is None:
            return
        members = block_containing(self._chunks, self._chunk_index) or []
        removed = 0
        cleared = []
        for chunk in members:
            removed += clear_chunk_clicks(self._clicks, chunk["index"], chunk["division"])
            cleared.append(int(chunk["index"]))
        save_clicks(clicks_path(self._output_dir), self._clicks)
        self._view.set_dots([])
        self._refresh_click_count()
        if removed:
            self._reconcile_saved_progress(cleared)
        else:
            self._refresh_open_file_progress()
        self._refresh_minimap()

    def _clear_file_points(self) -> None:
        if self._mode != "tiles" or not self._chunks or self._output_dir is None or self._clicks is None:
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
        removed = clear_file_clicks(self._clicks)
        save_clicks(clicks_path(self._output_dir), self._clicks)
        self._view.set_dots([])
        self._refresh_click_count()
        if removed:
            self._reconcile_saved_progress(None)
        else:
            self._refresh_open_file_progress()
        self._refresh_minimap()

    def _reconcile_saved_progress(self, cleared_indexes) -> None:
        """Move the saved place back when the points that held it are gone."""
        updated = reconcile_progress(
            self._chunks,
            self._clicks,
            self._progress,
            self._clicks["source"],
            cleared_indexes,
        )
        self._apply_progress(updated)

    def _apply_progress(self, document: dict | None) -> None:
        if document is self._progress:
            self._refresh_open_file_progress()
            return
        path = progress_path(self._output_dir)
        if document is None:
            self._progress = None
            if os.path.isfile(path):
                os.remove(path)
        else:
            save_progress(path, document)
            self._progress = document
        self._refresh_open_file_progress()

    def _add_region_point(self, overview_x: float, overview_y: float) -> None:
        if self._overview_size is None or self._bounds is None:
            return
        width, height = self._overview_size
        if not _inside_overview(overview_x, overview_y, width, height):
            return
        image_x, image_y = overview_point_to_layer0(
            overview_x, overview_y, self._bounds, width, height
        )
        self._region_points.append({"image_x": image_x, "image_y": image_y})
        self._refresh_region_overlay()

    def _remove_region_point(self, overview_x: float, overview_y: float) -> None:
        index = index_of_point_near(
            self._overview_pixel_points(),
            overview_x,
            overview_y,
            DOT_RADIUS,
        )
        if index is None:
            return
        del self._region_points[index]
        self._refresh_region_overlay()

    def _clear_region_points(self) -> None:
        if self._mode != "overview":
            return
        self._region_points = []
        self._refresh_region_overlay()

    def _approve_region(self) -> None:
        if (
            self._mode != "overview"
            or len(self._region_points) < 3
            or self._output_dir is None
            or self._source is None
            or self._overview_zoom is None
        ):
            return
        if not any(self._chunk_in_region(index) for index in range(len(self._chunks))):
            self.statusBar().showMessage("No tiles in this region")
            return
        document = new_region(self._source, self._overview_zoom)
        document["points"] = [dict(point) for point in self._region_points]
        save_region(region_path(self._output_dir), document)
        if not self._begin_tiles():
            try:
                self._show_overview_image()
            except Exception as exc:
                QMessageBox.critical(self, "Could not read CZI", str(exc))
                return
            self.statusBar().showMessage("No tiles in this region")
            return
        self.statusBar().showMessage(self._output_dir)

    def _return_to_overview(self) -> None:
        """Show the overview for the file already open, with its polygon still drawn."""
        if self._mode != "tiles" or self._czidoc is None or self._overview_zoom is None:
            return
        try:
            self._show_overview_image()
        except Exception as exc:
            QMessageBox.critical(self, "Could not read CZI", str(exc))

    def _begin_tiles(self) -> bool:
        """Show the saved chunk's block when that block meets the region."""
        resume = resume_chunk_index(self._chunks, self._clicks, self._progress)
        if resume is not None and self._block_meets_region(resume):
            return self._show_saved_tile(resume)
        return self._advance(-1, 1)

    def _block_meets_region(self, chunk_index: int) -> bool:
        members = block_containing(self._chunks, chunk_index)
        if not members:
            return False
        return any(self._chunk_in_region(int(member["index"])) for member in members)

    def _chunk_in_region(self, index: int) -> bool:
        return roi_intersects_polygon(self._chunks[index]["roi"], self._region_points)

    def _has_region_block(self, anchor: int, step: int) -> bool:
        """True when another block in that direction still meets the polygon."""
        blocks = group_blocks(self._chunks)
        found = block_list_index(blocks, anchor)
        if found is None:
            return False
        index = found + step
        while 0 <= index < len(blocks):
            if any(self._chunk_in_region(int(member["index"])) for member in blocks[index]):
                return True
            index += step
        return False

    def _show_overview_image(self) -> None:
        QApplication.setOverrideCursor(Qt.CursorShape.WaitCursor)
        try:
            array = read_czi_region(
                self._czidoc, self._layer0_roi(), self._plane, zoom=self._overview_zoom
            )
            display = image_for_display(array, self._pixel_type)
        finally:
            QApplication.restoreOverrideCursor()
        self._overview_image = display
        self._overview_size = (int(display.shape[1]), int(display.shape[0]))
        self._pasted_chunks = []
        self._block_origin = None
        self._tile_display = None
        self._adjust_timer.stop()
        self._mode = "overview"
        self._view.show_array(display)
        self._chunk_label.setText(self._overview_label())
        self._set_navigation_enabled(False)
        self._set_point_actions_enabled(False)
        self._hide_minimap()
        self._adjust_panel.setVisible(False)
        self._refresh_region_overlay()

    def _refresh_region_overlay(self) -> None:
        points = self._overview_pixel_points()
        polygon = points if len(points) >= 3 else None
        self._view.set_region_overlay(points, polygon, self._overview_click_points())
        self._position.setText(f"Region points: {len(points)}")
        self._set_region_actions_enabled(self._mode == "overview")
        self._return_button.setEnabled(False)

    def _overview_pixel_points(self) -> list[tuple[float, float]]:
        if self._overview_size is None or self._bounds is None:
            return []
        width, height = self._overview_size
        return [
            layer0_point_to_overview(point["image_x"], point["image_y"], self._bounds, width, height)
            for point in self._region_points
        ]

    def _overview_click_points(self) -> list[tuple[float, float]]:
        """Saved clicks as overview pixels, centered on each stored layer-0 pixel."""
        if self._overview_size is None or self._bounds is None or self._clicks is None:
            return []
        width, height = self._overview_size
        return [
            layer0_point_to_overview(
                click["image_x"] + 0.5,
                click["image_y"] + 0.5,
                self._bounds,
                width,
                height,
            )
            for click in self._clicks["clicks"]
        ]

    def _overview_label(self) -> str:
        width, height = self._overview_size
        steps = round(1 / self._overview_zoom)
        return f"Overview  1/{steps}  ({width}x{height})"

    def _layer0_roi(self) -> dict:
        bounds = self._bounds
        return {
            "x": bounds["x_start"],
            "y": bounds["y_start"],
            "width": bounds["x_end"] - bounds["x_start"],
            "height": bounds["y_end"] - bounds["y_start"],
        }

    def _hit_chunk(self, composite_x: float, composite_y: float):
        """Pasted chunk and chunk-local point under a composite click, or None."""
        if self._block_origin is None or not self._pasted_chunks:
            return None
        origin_x, origin_y = self._block_origin
        return chunk_local_point(
            self._pasted_chunks,
            origin_x,
            origin_y,
            composite_x,
            composite_y,
        )

    def _composite_pixel(self, chunk: dict, chunk_x: int, chunk_y: int) -> tuple[int, int]:
        """Chunk pixel as a pixel of the stitched block."""
        origin_x, origin_y = self._block_origin
        return (
            int(chunk["roi"]["x"]) - origin_x + int(chunk_x),
            int(chunk["roi"]["y"]) - origin_y + int(chunk_y),
        )

    def _block_dot_points(self) -> list[tuple[int, int]]:
        """Saved clicks on the pasted cells, in composite pixels."""
        if self._clicks is None or self._block_origin is None:
            return []
        points = []
        for chunk in self._pasted_chunks:
            for click in clicks_for_chunk(self._clicks, chunk["index"], chunk["division"]):
                points.append(self._composite_pixel(chunk, click["chunk_x"], click["chunk_y"]))
        return points

    def _sync_adjust_controls(self) -> None:
        value = self._color_slider.value()
        if value > 0:
            self._color_readout.setText(f"Brown {value}")
        elif value < 0:
            self._color_readout.setText(f"Blue {-value}")
        else:
            self._color_readout.setText("0")
        self._contrast_label.setText(f"Contrast {self._contrast_slider.value()}%")

    def _on_adjust_changed(self) -> None:
        """Schedule a tile redraw. Overview and minimap stay as stored."""
        self._sync_adjust_controls()
        if self._mode != "tiles" or self._tile_display is None:
            return
        self._adjust_timer.start(ADJUST_DELAY_MS)

    def _apply_pending_adjust(self) -> None:
        if self._mode != "tiles" or self._tile_display is None:
            return
        self._present_adjusted_tile()

    def _present_adjusted_tile(self) -> None:
        """Show the cached tile with the current color and contrast settings."""
        if self._tile_display is None:
            return
        self._view.show_array(
            adjust_display(
                self._tile_display,
                color=self._color_slider.value() / 100,
                contrast=self._contrast_slider.value() / 100,
            )
        )
        self._view.set_dots(self._block_dot_points())

    def _show_block(self, members: list[dict], pasted: dict) -> None:
        """Show one stitched block. ``_chunk_index`` becomes the block anchor."""
        self._adjust_timer.stop()
        if not members or self._czidoc is None:
            self._view.clear_image()
            self._position.setText("")
            self._chunk_label.setText("")
            self._pasted_chunks = []
            self._block_origin = None
            self._tile_display = None
            self._adjust_timer.stop()
            self._set_navigation_enabled(False)
            self._set_point_actions_enabled(False)
            self._return_button.setEnabled(False)
            self._hide_minimap()
            self._adjust_panel.setVisible(False)
            return

        origin_x, origin_y, width, height = block_bounds(members)
        array = compose_block(members, pasted)
        display = image_for_display(array, self._pixel_type)
        shown = pasted_members(members, pasted)
        anchor = block_anchor(members)
        rows = [int(chunk["row"]) for chunk in members]
        columns = [int(chunk["column"]) for chunk in members]
        max_row = max(int(item["row"]) for item in self._chunks)
        max_column = max(int(item["column"]) for item in self._chunks)
        self._pasted_chunks = shown
        self._block_origin = (origin_x, origin_y)
        self._tile_display = display
        self._mode = "tiles"
        self._chunk_index = int(anchor["index"])
        self._present_adjusted_tile()
        self._adjust_panel.setVisible(True)
        self._position.setText(
            f"Rows : {min(rows)}\u2013{max(rows)}/{max_row}    "
            f"Columns : {min(columns)}\u2013{max(columns)}/{max_column}"
        )
        self._chunk_label.setText(
            f"r{min(rows)}\u2013{max(rows)} c{min(columns)}\u2013{max(columns)}  "
            f"({origin_x}, {origin_y}, {width}x{height})"
        )
        self._previous.setEnabled(self._has_region_block(self._chunk_index, -1))
        self._next.setEnabled(self._has_region_block(self._chunk_index, 1))
        self._set_point_actions_enabled(True)
        self._set_region_actions_enabled(False)
        self._return_button.setEnabled(True)
        self._refresh_minimap()

    def _on_minimap_click(self, local_x: float, local_y: float) -> None:
        """Open the block under a click on the minimap."""
        if self._loading or self._mode != "tiles" or self._minimap_crop is None:
            return
        if self._bounds is None or self._overview_size is None or not self._chunks:
            return
        left, top, width, height = self._minimap_crop
        if not (0 <= local_x < width and 0 <= local_y < height):
            return
        overview_width, overview_height = self._overview_size
        image_x, image_y = overview_point_to_layer0(
            left + local_x,
            top + local_y,
            self._bounds,
            overview_width,
            overview_height,
        )
        current = block_containing(self._chunks, self._chunk_index)
        if not current:
            return
        anchor = block_anchor(current)
        block_row, block_column = block_key(anchor)
        target = chunk_at_point(
            block_neighborhood(self._chunks, block_row, block_column),
            image_x,
            image_y,
        )
        if target is None:
            return
        target_members = block_containing(self._chunks, target["index"])
        if not target_members:
            return
        target_anchor = int(block_anchor(target_members)["index"])
        if target_anchor == self._chunk_index:
            return
        self._jump_to_block(target_anchor)

    def _jump_to_block(self, anchor: int) -> None:
        """Show one block directly. A failed read leaves the current block in place."""
        members = block_containing(self._chunks, anchor)
        if not members:
            self.statusBar().showMessage("Could not open that tile")
            return
        self._loading = True
        QApplication.setOverrideCursor(Qt.CursorShape.WaitCursor)
        try:
            pasted, _any_content = self._decode_block(members)
        finally:
            QApplication.restoreOverrideCursor()
            self._loading = False
        if not pasted or not self._present_block(members, pasted):
            self.statusBar().showMessage("Could not open that tile")

    def _refresh_minimap(self) -> None:
        """Redraw the neighboring blocks from the cached overview."""
        if (
            self._mode != "tiles"
            or self._overview_image is None
            or self._overview_size is None
            or self._bounds is None
            or not self._chunks
        ):
            self._hide_minimap()
            return
        members = block_containing(self._chunks, self._chunk_index)
        if not members:
            self._hide_minimap()
            return
        block_row, block_column = block_key(block_anchor(members))
        neighbors = block_neighborhood(self._chunks, block_row, block_column)
        if not neighbors:
            self._hide_minimap()
            return
        left, top, width, height = overview_crop(self._bounds, self._overview_size, neighbors)
        image = self._overview_image
        limit_height, limit_width = image.shape[:2]
        if left >= limit_width or top >= limit_height:
            self._hide_minimap()
            return
        width = min(width, limit_width - left)
        height = min(height, limit_height - top)
        if width <= 0 or height <= 0:
            self._hide_minimap()
            return
        self._minimap_crop = (left, top, width, height)
        self._minimap.show_array(image[top : top + height, left : left + width])
        self._minimap.set_minimap_overlay(
            [self._roi_crop_rect(item["roi"]) for item in neighbors],
            [self._roi_crop_rect(item["roi"]) for item in members],
            self._minimap_crosses(neighbors),
        )
        self._minimap.setVisible(True)

    def _hide_minimap(self) -> None:
        self._minimap_crop = None
        self._minimap.clear_image()
        self._minimap.setVisible(False)

    def _roi_crop_rect(self, roi: dict) -> tuple[float, float, float, float]:
        """One tile's rectangle in minimap pixels."""
        x0, y0 = self._crop_local(roi["x"], roi["y"])
        x1, y1 = self._crop_local(roi["x"] + roi["width"], roi["y"] + roi["height"])
        left, right = min(x0, x1), max(x0, x1)
        top, bottom = min(y0, y1), max(y0, y1)
        return left, top, right - left, bottom - top

    def _crop_local(self, image_x: float, image_y: float) -> tuple[float, float]:
        overview_width, overview_height = self._overview_size
        overview_x, overview_y = layer0_point_to_overview(
            image_x, image_y, self._bounds, overview_width, overview_height
        )
        left, top, _, _ = self._minimap_crop
        return overview_x - left, overview_y - top

    def _minimap_crosses(self, neighbors: list[dict]) -> list[tuple[float, float]]:
        """Saved clicks in the neighborhood, centered on each layer-0 pixel."""
        if self._clicks is None:
            return []
        points = []
        for neighbor in neighbors:
            for click in clicks_for_chunk(self._clicks, neighbor["index"], neighbor["division"]):
                points.append(self._crop_local(click["image_x"] + 0.5, click["image_y"] + 0.5))
        return points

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
        self._mode = None
        self._source = None
        self._bounds = None
        self._overview_zoom = None
        self._overview_size = None
        self._overview_image = None
        self._minimap_crop = None
        self._region_points = []
        self._pasted_chunks = []
        self._block_origin = None
        self._tile_display = None
        self._adjust_timer.stop()
        self._view.clear_image()
        self._hide_minimap()
        self._adjust_panel.setVisible(False)
        self._chunk_label.setText("")
        self._position.setText("")
        self._set_navigation_enabled(False)
        self._set_point_actions_enabled(False)
        self._set_region_actions_enabled(False)
        self._return_button.setEnabled(False)
        self._refresh_click_count()
        self._refresh_error_count()

    def _set_file_list(self, paths) -> None:
        self._file_list.blockSignals(True)
        self._file_list.clear()
        for path in sorted(paths, key=lambda item: os.path.basename(item).lower()):
            listed = QListWidgetItem(os.path.basename(path))
            listed.setData(Qt.ItemDataRole.UserRole, os.path.abspath(path))
            self._file_list.addItem(listed)
        self._file_list.blockSignals(False)
        self._refresh_file_list_progress()

    def _results_directory_for(self, source: str) -> str:
        return os.path.join(self._results_dir, os.path.basename(source))

    def _list_item_for(self, source: str) -> QListWidgetItem | None:
        wanted = os.path.abspath(source)
        for row in range(self._file_list.count()):
            item = self._file_list.item(row)
            if item.data(Qt.ItemDataRole.UserRole) == wanted:
                return item
        return None

    def _apply_place(self, item: QListWidgetItem, place: dict | None, source: str) -> None:
        name = os.path.basename(source)
        if place is None:
            item.setData(PROGRESS_ROLE, None)
            item.setToolTip(f"{name}\nNot started")
            return
        item.setData(PROGRESS_ROLE, place["fraction"])
        item.setToolTip(
            f"{name}\n"
            f"Row : {place['row']}/{place['max_row']}    "
            f"Column : {place['column']}/{place['max_column']}"
        )

    def _refresh_file_list_progress(self) -> None:
        for row in range(self._file_list.count()):
            item = self._file_list.item(row)
            source = item.data(Qt.ItemDataRole.UserRole)
            try:
                place = file_progress(self._results_directory_for(source), source, DIVISION)
            except Exception:
                place = None
            self._apply_place(item, place, source)
        self._file_list.viewport().update()

    def _refresh_open_file_progress(self) -> None:
        if not self._chunks or self._clicks is None:
            return
        source = self._clicks["source"]
        item = self._list_item_for(source)
        if item is None:
            return
        place = place_from_chunks(
            self._chunks,
            resume_chunk_index(self._chunks, self._clicks, self._progress),
        )
        self._apply_place(item, place, source)
        self._file_list.viewport().update()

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

    def _set_region_actions_enabled(self, enabled: bool) -> None:
        self._clear_region_button.setEnabled(enabled)
        self._approve_button.setEnabled(enabled and len(self._region_points) >= 3)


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


def _inside_overview(overview_x: float, overview_y: float, width: int, height: int) -> bool:
    """True when a click lands on an overview pixel. Each pixel covers ``[i, i + 1)``."""
    x = float(overview_x)
    y = float(overview_y)
    if not math.isfinite(x) or not math.isfinite(y):
        return False
    return 0 <= x < width and 0 <= y < height


def main(results_dir: str = "results") -> int:
    app = QApplication.instance() or QApplication([])
    window = MainWindow(results_dir=results_dir)
    window.show()
    return app.exec()
