import json
import os

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

import pytest
from PySide6.QtCore import QPoint, Qt
from PySide6.QtGui import QColor, QImage, QPainter
from PySide6.QtWidgets import QApplication, QListWidget, QListWidgetItem, QMessageBox

from gui.clicks import new_clicks, record_click, save_clicks
from gui.file_progress import file_progress, place_from_chunks, place_percent
from gui.progress import load_progress, new_progress, save_progress, progress_path
from gui.window import BAR_COLOR, PROGRESS_ROLE, FileProgressDelegate, MainWindow
from utils import plan_czi_chunks


def _metadata():
    return {
        "geometry": {
            "dimensions": {
                "X": {"start": 0, "end": 250},
                "Y": {"start": 0, "end": 200},
            }
        },
        "subblocks": {
            "layer0": {
                "tile_size": {"width": 120, "height": 80},
                "nominal_stride_px": {"x": 100, "y": 60},
                "measured_stride_px": None,
            }
        },
    }


def _write_metadata(results_dir):
    metadata = _metadata()
    with open(os.path.join(results_dir, "metadata.json"), "w", encoding="utf-8") as handle:
        json.dump(metadata, handle)
    return plan_czi_chunks(metadata, division="stride")


def test_place_percent_labels_the_ends_and_a_short_start():
    assert place_percent(1) == "100%"
    assert place_percent(0.5) == "50%"
    assert place_percent(1 / 2000) == "<1%"


def test_place_from_chunks_uses_the_viewers_row_and_column():
    chunks = plan_czi_chunks(_metadata(), division="stride")
    place = place_from_chunks(chunks, 0)

    assert place["index"] == 0
    assert place["count"] == len(chunks)
    assert place["fraction"] == pytest.approx(1 / len(chunks))
    assert place["row"] == chunks[0]["row"]
    assert place["column"] == chunks[0]["column"]
    assert place["max_row"] == max(chunk["row"] for chunk in chunks)
    assert place["max_column"] == max(chunk["column"] for chunk in chunks)
    assert place_from_chunks(chunks, None) is None
    assert place_from_chunks([], 0) is None


def test_file_progress_is_absent_until_the_file_has_been_started(tmp_path):
    source = os.path.join(tmp_path, "slide.czi")
    assert file_progress(os.path.join(tmp_path, "missing"), source) is None

    results = tmp_path / "results"
    results.mkdir()
    assert file_progress(results, source) is None


def test_file_progress_uses_the_furthest_saved_place(tmp_path):
    source = os.path.join(tmp_path, "data", "slide.czi")
    os.makedirs(os.path.dirname(source))
    results = tmp_path / "results" / "slide.czi"
    results.mkdir(parents=True)
    chunks = _write_metadata(results)
    save_progress(progress_path(results), new_progress(source, chunks[1]))

    saved = file_progress(results, source)
    assert saved["index"] == 1
    assert saved["fraction"] == pytest.approx(2 / len(chunks))
    assert saved["row"] == chunks[1]["row"]
    assert saved["column"] == chunks[1]["column"]

    clicks = new_clicks(source)
    clicks["clicks"].append(record_click(chunks[4], 1, 1))
    save_clicks(os.path.join(results, "clicks.json"), clicks)

    further = file_progress(results, source)
    assert further["index"] == 4
    assert further["fraction"] == pytest.approx(5 / len(chunks))


def test_file_progress_is_absent_without_metadata(tmp_path):
    source = os.path.join(tmp_path, "slide.czi")
    results = tmp_path / "slide.czi"
    results.mkdir()
    chunk = {
        "index": 0,
        "row": 0,
        "column": 0,
        "division": "stride",
        "roi": {"x": 0, "y": 0, "width": 10, "height": 10},
    }
    save_progress(progress_path(results), new_progress(source, chunk))

    assert file_progress(results, source) is None


def test_last_chunk_is_complete(tmp_path):
    source = os.path.join(tmp_path, "slide.czi")
    results = tmp_path / "slide.czi"
    results.mkdir()
    chunks = _write_metadata(results)
    save_progress(progress_path(results), new_progress(source, chunks[-1]))

    place = file_progress(results, source)
    assert place["fraction"] == 1
    assert place_percent(place["fraction"]) == "100%"


def _app():
    return QApplication.instance() or QApplication([])


def test_file_list_shows_progress_for_started_files_only(tmp_path):
    _app()
    data = tmp_path / "data"
    data.mkdir()
    started = data / "b_started.czi"
    fresh = data / "a_fresh.czi"
    started.write_bytes(b"")
    fresh.write_bytes(b"")
    results = tmp_path / "results" / "b_started.czi"
    results.mkdir(parents=True)
    chunks = _write_metadata(results)
    save_progress(progress_path(results), new_progress(started, chunks[3]))

    window = MainWindow(results_dir=str(tmp_path / "results"))
    window._set_file_list([str(fresh), str(started)])

    fresh_item = window._file_list.item(0)
    started_item = window._file_list.item(1)
    assert fresh_item.text() == "a_fresh.czi"
    assert fresh_item.data(PROGRESS_ROLE) is None
    assert "Not started" in fresh_item.toolTip()
    assert started_item.data(PROGRESS_ROLE) == pytest.approx(4 / len(chunks))
    assert f"Row : {chunks[3]['row']}/{max(chunk['row'] for chunk in chunks)}" in started_item.toolTip()


def test_a_bad_progress_file_does_not_hide_the_rest_of_the_list(tmp_path):
    _app()
    data = tmp_path / "data"
    data.mkdir()
    bad = data / "a.czi"
    good = data / "b.czi"
    bad.write_bytes(b"")
    good.write_bytes(b"")
    bad_results = tmp_path / "results" / "a.czi"
    good_results = tmp_path / "results" / "b.czi"
    bad_results.mkdir(parents=True)
    good_results.mkdir()
    with open(bad_results / "progress.json", "w", encoding="utf-8") as handle:
        json.dump({"chunk_index": 1}, handle)
    chunks = _write_metadata(good_results)
    save_progress(progress_path(good_results), new_progress(good, chunks[0]))

    window = MainWindow(results_dir=str(tmp_path / "results"))
    window._set_file_list([str(bad), str(good)])

    assert window._file_list.count() == 2
    assert window._file_list.item(0).data(PROGRESS_ROLE) is None
    assert window._file_list.item(1).data(PROGRESS_ROLE) == pytest.approx(1 / len(chunks))


def test_open_file_progress_follows_the_furthest_click(tmp_path):
    _app()
    source = os.path.join(tmp_path, "slide.czi")
    chunks = plan_czi_chunks(_metadata(), division="stride")
    window = MainWindow(results_dir=str(tmp_path))
    window._set_file_list([source])
    window._chunks = chunks
    window._clicks = new_clicks(source)
    window._clicks["clicks"].append(record_click(chunks[2], 1, 1))
    window._progress = None

    window._refresh_open_file_progress()

    item = window._file_list.item(0)
    assert item.data(PROGRESS_ROLE) == pytest.approx(3 / len(chunks))


def test_clearing_tile_points_moves_the_bar_back_to_the_remaining_point(tmp_path):
    _app()
    source = os.path.join(tmp_path, "slide.czi")
    chunks = plan_czi_chunks(_metadata(), division="stride")
    window = MainWindow(results_dir=str(tmp_path))
    window._set_file_list([source])
    window._output_dir = str(tmp_path)
    window._mode = "tiles"
    window._chunks = chunks
    window._chunk_index = 2
    window._clicks = new_clicks(source)
    survivor = next(chunk for chunk in chunks if chunk["row"] == 3)
    window._clicks["clicks"].extend(
        [
            record_click(chunks[0], 1, 1),
            record_click(chunks[2], 1, 1),
            record_click(survivor, 1, 1),
        ]
    )
    window._progress = new_progress(source, chunks[2])
    save_progress(progress_path(tmp_path), window._progress)

    window._clear_tile_points()

    item = window._file_list.item(0)
    assert [click["chunk_index"] for click in window._clicks["clicks"]] == [survivor["index"]]
    assert item.data(PROGRESS_ROLE) == pytest.approx((survivor["index"] + 1) / len(chunks))
    assert load_progress(progress_path(tmp_path), source)["chunk_index"] == survivor["index"]


def test_clearing_file_points_clears_the_bar(tmp_path, monkeypatch):
    _app()
    source = os.path.join(tmp_path, "slide.czi")
    chunks = plan_czi_chunks(_metadata(), division="stride")
    window = MainWindow(results_dir=str(tmp_path))
    window._set_file_list([source])
    window._output_dir = str(tmp_path)
    window._mode = "tiles"
    window._chunks = chunks
    window._chunk_index = 2
    window._clicks = new_clicks(source)
    window._clicks["clicks"].append(record_click(chunks[2], 1, 1))
    window._progress = new_progress(source, chunks[2])
    save_progress(progress_path(tmp_path), window._progress)
    monkeypatch.setattr(
        QMessageBox,
        "question",
        lambda *args, **kwargs: QMessageBox.StandardButton.Yes,
    )

    window._clear_file_points()

    item = window._file_list.item(0)
    assert item.data(PROGRESS_ROLE) is None
    assert "Not started" in item.toolTip()
    assert load_progress(progress_path(tmp_path), source) is None
    assert window._clicks["clicks"] == []


def _blue_pixels(fraction):
    _app()
    widget = QListWidget()
    delegate = FileProgressDelegate(widget)
    widget.setItemDelegate(delegate)
    item = QListWidgetItem("0806_CD14.czi")
    if fraction is not None:
        item.setData(PROGRESS_ROLE, fraction)
    widget.addItem(item)
    widget.resize(280, 80)
    widget.show()
    image = QImage(widget.size(), QImage.Format.Format_RGB32)
    image.fill(Qt.GlobalColor.white)
    painter = QPainter(image)
    widget.render(painter, QPoint(0, 0))
    painter.end()
    filled = 0
    for y in range(image.height()):
        for x in range(image.width()):
            color = QColor(image.pixel(x, y))
            if color.red() < 80 and color.blue() > 150 and color.green() > 80:
                filled += 1
    return filled


def test_the_list_bar_fills_in_proportion_to_progress():
    empty = _blue_pixels(None)
    half = _blue_pixels(0.5)
    full = _blue_pixels(1)

    assert empty == 0
    assert half > empty
    assert full > half
