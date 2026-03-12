"""
ui_main.py — PySide6 main window and all UI widgets for AquaLens AI.

Sections:
  • Import area     — Drag-and-drop / file-dialog to pick a video file.
  • Controls        — Scan, Inference, Cancel, FPS slider, top-N, model picker.
  • Live chart      — PyQtGraph density plot updated in real-time during scan.
  • Video preview   — Throttled frame display while scanning.
  • Result panel    — Best frame (scan) with scan-score overlay.
  • Inference gallery — Scrollable grid of ALL YOLO-annotated frames + stats.
  • ROI dialog      — Click-to-draw exclusion polygon on a sample frame.
"""

from __future__ import annotations

import os
from pathlib import Path
from typing import Optional

import cv2
import numpy as np
import pyqtgraph as pg
from numpy.typing import NDArray
from PySide6.QtCore import Qt, QMimeData, Slot
from PySide6.QtGui import (
    QColor,
    QDragEnterEvent,
    QDropEvent,
    QFont,
    QImage,
    QMouseEvent,
    QPainter,
    QPalette,
    QPen,
    QPixmap,
)
from PySide6.QtWidgets import (
    QApplication,
    QDialog,
    QFileDialog,
    QFrame,
    QGridLayout,
    QGroupBox,
    QHBoxLayout,
    QLabel,
    QMainWindow,
    QMessageBox,
    QProgressBar,
    QPushButton,
    QScrollArea,
    QSizePolicy,
    QSlider,
    QSpinBox,
    QStatusBar,
    QVBoxLayout,
    QWidget,
)

from worker import ScanWorker, InferenceWorker


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

Frame = NDArray[np.uint8]

_VIDEO_EXTENSIONS: set[str] = {".mp4", ".avi", ".mkv", ".mov", ".wmv", ".flv"}

# Thumbnail size for the inference gallery cards
_GALLERY_THUMB_W: int = 380
_GALLERY_THUMB_H: int = 240


def _ndarray_to_pixmap(frame: Frame, max_size: tuple[int, int] | None = None) -> QPixmap:
    """Convert a BGR numpy array to a QPixmap, scaling to fit *max_size*
    while preserving aspect ratio.  The image is never cropped."""
    rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
    h, w, ch = rgb.shape
    bytes_per_line = ch * w
    qimg = QImage(rgb.data, w, h, bytes_per_line, QImage.Format.Format_RGB888)
    pix = QPixmap.fromImage(qimg)
    if max_size is not None:
        target_w, target_h = max_size
        if target_w > 0 and target_h > 0:
            pix = pix.scaled(
                target_w,
                target_h,
                Qt.AspectRatioMode.KeepAspectRatio,
                Qt.TransformationMode.SmoothTransformation,
            )
    return pix


# ╔══════════════════════════════════════════════════════════════════════════╗
# ║  ROI Calibration Dialog                                                 ║
# ╚══════════════════════════════════════════════════════════════════════════╝


class _ROICanvas(QLabel):
    """Interactive canvas for drawing an exclusion polygon on a frame."""

    def __init__(self, pixmap: QPixmap, parent: QWidget | None = None) -> None:
        super().__init__(parent)
        self._base_pixmap: QPixmap = pixmap
        self._points: list[tuple[int, int]] = []
        self._scale_x: float = 1.0
        self._scale_y: float = 1.0
        self.setPixmap(pixmap)
        self.setAlignment(Qt.AlignmentFlag.AlignCenter)
        self.setCursor(Qt.CursorShape.CrossCursor)

    @property
    def polygon_points(self) -> list[tuple[int, int]]:
        return self._points

    def mousePressEvent(self, ev: QMouseEvent) -> None:
        if ev.button() != Qt.MouseButton.LeftButton:
            return
        pos = ev.position()
        x = int(pos.x() * self._scale_x)
        y = int(pos.y() * self._scale_y)
        self._points.append((x, y))
        self._redraw()

    def clear_points(self) -> None:
        self._points.clear()
        self._redraw()

    def _redraw(self) -> None:
        canvas = self._base_pixmap.copy()
        painter = QPainter(canvas)
        pen = QPen(QColor(255, 50, 50, 200), 2)
        painter.setPen(pen)
        pts = self._points
        inv_sx = 1.0 / self._scale_x if self._scale_x else 1.0
        inv_sy = 1.0 / self._scale_y if self._scale_y else 1.0

        for i, (px, py) in enumerate(pts):
            sx = int(px * inv_sx)
            sy = int(py * inv_sy)
            painter.drawEllipse(sx - 4, sy - 4, 8, 8)
            if i > 0:
                prev = pts[i - 1]
                painter.drawLine(
                    int(prev[0] * inv_sx),
                    int(prev[1] * inv_sy),
                    sx,
                    sy,
                )
        if len(pts) > 2:
            painter.drawLine(
                int(pts[-1][0] * inv_sx),
                int(pts[-1][1] * inv_sy),
                int(pts[0][0] * inv_sx),
                int(pts[0][1] * inv_sy),
            )
        painter.end()
        self.setPixmap(canvas)

    def resizeEvent(self, event) -> None:
        super().resizeEvent(event)
        base_w = self._base_pixmap.width() or 1
        base_h = self._base_pixmap.height() or 1
        self._scale_x = base_w / max(self.width(), 1)
        self._scale_y = base_h / max(self.height(), 1)


class ROIDialog(QDialog):
    """Dialog that shows a sample frame and lets the user draw an exclusion
    polygon by clicking vertices."""

    def __init__(
        self,
        sample_frame: Frame,
        parent: QWidget | None = None,
    ) -> None:
        super().__init__(parent)
        self.setWindowTitle("ROI Calibration — Exclusion Zone")
        self.setMinimumSize(800, 600)

        pix = _ndarray_to_pixmap(sample_frame)
        self._canvas = _ROICanvas(pix)

        btn_clear = QPushButton("Clear Points")
        btn_clear.clicked.connect(self._canvas.clear_points)

        btn_ok = QPushButton("Accept")
        btn_ok.clicked.connect(self.accept)

        btn_cancel = QPushButton("Cancel")
        btn_cancel.clicked.connect(self.reject)

        btn_row = QHBoxLayout()
        btn_row.addWidget(btn_clear)
        btn_row.addStretch()
        btn_row.addWidget(btn_ok)
        btn_row.addWidget(btn_cancel)

        info = QLabel(
            "Click on the frame to draw an exclusion polygon.\n"
            "The area inside the polygon will be ignored by the analysis."
        )
        info.setAlignment(Qt.AlignmentFlag.AlignCenter)
        info.setStyleSheet("color: #ccc; padding: 6px;")

        layout = QVBoxLayout(self)
        layout.addWidget(info)
        layout.addWidget(self._canvas, 1)
        layout.addLayout(btn_row)

    @property
    def polygon_points(self) -> list[tuple[int, int]]:
        return self._canvas.polygon_points


# ╔══════════════════════════════════════════════════════════════════════════╗
# ║  Drag-and-drop area                                                     ║
# ╚══════════════════════════════════════════════════════════════════════════╝


class _DropArea(QLabel):
    """Label that accepts drag-and-drop of video files."""

    def __init__(self, parent: QWidget | None = None) -> None:
        super().__init__(parent)
        self.setAcceptDrops(True)
        self.setAlignment(Qt.AlignmentFlag.AlignCenter)
        self.setMinimumHeight(80)
        self.setStyleSheet(
            "QLabel {"
            "  border: 2px dashed #555;"
            "  border-radius: 12px;"
            "  color: #888;"
            "  font-size: 14px;"
            "  padding: 16px;"
            "}"
        )
        self.setText("Drag a video file here\nor use the button below")

        self.file_dropped: Optional[callable] = None  # type: ignore[type-arg]

    def dragEnterEvent(self, event: QDragEnterEvent) -> None:
        mime: QMimeData | None = event.mimeData()
        if mime and mime.hasUrls():
            event.acceptProposedAction()

    def dropEvent(self, event: QDropEvent) -> None:
        mime: QMimeData | None = event.mimeData()
        if not mime or not mime.hasUrls():
            return
        url = mime.urls()[0]
        path = url.toLocalFile()
        if Path(path).suffix.lower() in _VIDEO_EXTENSIONS:
            if self.file_dropped:
                self.file_dropped(path)
        else:
            QMessageBox.warning(
                self,
                "Unsupported Format",
                f"The file \"{Path(path).name}\" is not a supported video format.",
            )


# ╔══════════════════════════════════════════════════════════════════════════╗
# ║  Gallery Card — one inference result in the scrollable gallery          ║
# ╚══════════════════════════════════════════════════════════════════════════╝


class _GalleryCard(QFrame):
    """A single card in the inference results gallery.

    Displays a thumbnail of the annotated frame together with frame index,
    YOLO detection count, and OpenCV scan score.
    """

    def __init__(
        self,
        annotated_frame: Frame,
        frame_idx: int,
        fish_count: int,
        cv_score: float,
        rank: int,
        parent: QWidget | None = None,
    ) -> None:
        super().__init__(parent)
        self.setStyleSheet(
            "QFrame {"
            "  background: #222;"
            "  border: 1px solid #3a3a3a;"
            "  border-radius: 10px;"
            "}"
        )

        layout = QVBoxLayout(self)
        layout.setContentsMargins(8, 8, 8, 8)
        layout.setSpacing(6)

        # Rank badge
        rank_lbl = QLabel(f"#{rank}")
        rank_lbl.setAlignment(Qt.AlignmentFlag.AlignCenter)
        if rank == 1:
            rank_lbl.setStyleSheet(
                "background: #f5a623; color: #000; font-weight: bold; "
                "font-size: 14px; border-radius: 4px; padding: 2px 8px;"
            )
        elif rank <= 3:
            rank_lbl.setStyleSheet(
                "background: #42d4f5; color: #000; font-weight: bold; "
                "font-size: 13px; border-radius: 4px; padding: 2px 8px;"
            )
        else:
            rank_lbl.setStyleSheet(
                "background: #444; color: #ccc; font-weight: bold; "
                "font-size: 12px; border-radius: 4px; padding: 2px 8px;"
            )
        layout.addWidget(rank_lbl, 0, Qt.AlignmentFlag.AlignCenter)

        # Thumbnail
        pix = _ndarray_to_pixmap(annotated_frame, max_size=(_GALLERY_THUMB_W, _GALLERY_THUMB_H))
        thumb_lbl = QLabel()
        thumb_lbl.setPixmap(pix)
        thumb_lbl.setAlignment(Qt.AlignmentFlag.AlignCenter)
        thumb_lbl.setStyleSheet("border: none; background: transparent;")
        layout.addWidget(thumb_lbl)

        # Stats row
        stats_lbl = QLabel(
            f"<span style='color:#42d4f5;font-size:13px;'>"
            f"Frame #{frame_idx}</span>"
            f"<br>"
            f"<span style='color:#4aed88;font-size:15px;font-weight:bold;'>"
            f"🐟 {fish_count} detections</span>"
            f"<br>"
            f"<span style='color:#888;font-size:11px;'>"
            f"Score OpenCV: {cv_score:.0f}</span>"
        )
        stats_lbl.setAlignment(Qt.AlignmentFlag.AlignCenter)
        stats_lbl.setTextFormat(Qt.TextFormat.RichText)
        stats_lbl.setStyleSheet("border: none; background: transparent; padding: 4px;")
        layout.addWidget(stats_lbl)


# ╔══════════════════════════════════════════════════════════════════════════╗
# ║  Inference Results Dialog                                               ║
# ╚══════════════════════════════════════════════════════════════════════════╝


class InferenceResultsDialog(QDialog):
    """Full-screen dialog showing all YOLO inference results in a scrollable
    grid with summary statistics."""

    _COLUMNS = 3

    def __init__(self, parent: QWidget | None = None) -> None:
        super().__init__(parent)
        self.setWindowTitle("AquaLens AI — YOLO Inference Results")
        self.setMinimumSize(1100, 700)

        # ---- Summary stats bar ----
        self._lbl_summary = QLabel("Processing candidates…")
        self._lbl_summary.setAlignment(Qt.AlignmentFlag.AlignCenter)
        self._lbl_summary.setStyleSheet(
            "background: #1a2a3a; border-radius: 8px; padding: 12px; "
            "color: #42d4f5; font-size: 15px; font-weight: bold;"
        )
        self._lbl_summary.setMinimumHeight(50)

        # ---- Scrollable grid ----
        self._grid_widget = QWidget()
        self._grid_layout = QGridLayout(self._grid_widget)
        self._grid_layout.setSpacing(12)
        self._grid_layout.setContentsMargins(12, 12, 12, 12)

        self._scroll = QScrollArea()
        self._scroll.setWidgetResizable(True)
        self._scroll.setWidget(self._grid_widget)
        self._scroll.setStyleSheet(
            "QScrollArea { border: none; background: #1e1e1e; }"
        )

        # ---- Close button ----
        btn_close = QPushButton("Close")
        btn_close.setStyleSheet(
            "QPushButton { background-color: #8a1a1a; color: white; "
            "padding: 8px 28px; font-size: 13px; font-weight: bold; "
            "border-radius: 6px; }"
            "QPushButton:hover { background-color: #a82121; }"
        )
        btn_close.clicked.connect(self.accept)

        # ---- Layout ----
        root = QVBoxLayout(self)
        root.addWidget(self._lbl_summary)
        root.addWidget(self._scroll, 1)
        root.addWidget(btn_close, 0, Qt.AlignmentFlag.AlignCenter)

        # Tracking data
        self._card_count: int = 0
        self._total_fish: int = 0
        self._max_fish: int = 0
        self._min_fish: int = 999_999
        self._counts: list[int] = []

    def add_candidate_card(
        self,
        annotated_frame: Frame,
        frame_idx: int,
        fish_count: int,
        cv_score: float,
    ) -> None:
        """Add a new card to the gallery grid (called from the main window
        as each candidate result arrives)."""
        self._card_count += 1
        self._total_fish += fish_count
        self._counts.append(fish_count)
        self._max_fish = max(self._max_fish, fish_count)
        self._min_fish = min(self._min_fish, fish_count)

        card = _GalleryCard(
            annotated_frame, frame_idx, fish_count, cv_score,
            rank=self._card_count,
        )
        row = (self._card_count - 1) // self._COLUMNS
        col = (self._card_count - 1) % self._COLUMNS
        self._grid_layout.addWidget(card, row, col)

        # Live-update summary
        avg = self._total_fish / self._card_count if self._card_count else 0
        self._lbl_summary.setText(
            f"📊  {self._card_count} images processed  |  "
            f"🐟 Total: {self._total_fish}  |  "
            f"Avg: {avg:.1f}  |  "
            f"Max: {self._max_fish}  |  "
            f"Min: {self._min_fish}"
        )

    def set_final_summary(self, best_idx: int, best_count: int) -> None:
        """Update the summary bar with the final best-frame info."""
        avg = self._total_fish / self._card_count if self._card_count else 0
        self._lbl_summary.setText(
            f"📊  {self._card_count} images analyzed  |  "
            f"🐟 Total: {self._total_fish}  |  "
            f"Avg: {avg:.1f}  |  "
            f"Max: {self._max_fish}  |  "
            f"Min: {self._min_fish}  |  "
            f"🏆 Best: Frame #{best_idx} ({best_count} 🐟)"
        )


# ╔══════════════════════════════════════════════════════════════════════════╗
# ║  Main Window                                                            ║
# ╚══════════════════════════════════════════════════════════════════════════╝


class MainWindow(QMainWindow):
    """AquaLens AI — main application window with two-step workflow."""

    def __init__(self) -> None:
        super().__init__()
        self.setWindowTitle("AquaLens AI — Underwater Video Analysis")
        self.setMinimumSize(1100, 780)

        self._video_path: str = ""
        self._scan_worker: ScanWorker | None = None
        self._inference_worker: InferenceWorker | None = None
        self._roi_polygon: list[tuple[int, int]] = []
        self._model_path: str = "yolov8n.pt"

        # Candidates from last scan (kept for inference)
        self._last_candidates: list[tuple[int, float]] = []

        # Gallery dialog (kept alive during inference)
        self._gallery_dialog: InferenceResultsDialog | None = None

        # Data for live chart
        self._chart_x: list[int] = []
        self._chart_y: list[float] = []

        self._build_ui()

    # ------------------------------------------------------------------
    # UI construction
    # ------------------------------------------------------------------

    def _build_ui(self) -> None:
        central = QWidget()
        self.setCentralWidget(central)
        root = QVBoxLayout(central)
        root.setSpacing(10)
        root.setContentsMargins(14, 14, 14, 14)

        # ---- Title bar ----
        title = QLabel("🐟  AquaLens AI")
        title.setFont(QFont("Segoe UI", 22, QFont.Weight.Bold))
        title.setStyleSheet("color: #42d4f5; padding: 4px 0;")
        title.setAlignment(Qt.AlignmentFlag.AlignCenter)
        root.addWidget(title)

        # ---- Top row: Import + Controls ----
        top_row = QHBoxLayout()

        # -- Import section --
        import_group = QGroupBox("Import Video")
        import_layout = QVBoxLayout(import_group)
        self._drop_area = _DropArea()
        self._drop_area.file_dropped = self._on_file_selected
        import_layout.addWidget(self._drop_area)

        btn_browse = QPushButton("📂  Select file…")
        btn_browse.setStyleSheet("padding: 8px;")
        btn_browse.clicked.connect(self._browse_file)
        import_layout.addWidget(btn_browse)

        self._lbl_file = QLabel("No file selected")
        self._lbl_file.setStyleSheet("color: #aaa; font-size: 12px;")
        self._lbl_file.setWordWrap(True)
        import_layout.addWidget(self._lbl_file)

        top_row.addWidget(import_group, 1)

        # -- Controls section --
        ctrl_group = QGroupBox("Settings")
        ctrl_layout = QVBoxLayout(ctrl_group)

        # Analysis FPS slider
        lbl_fps = QLabel("Analysis FPS:")
        self._slider_fps = QSlider(Qt.Orientation.Horizontal)
        self._slider_fps.setRange(1, 30)
        self._slider_fps.setValue(5)
        self._slider_fps.setTickInterval(1)
        self._slider_fps.setTickPosition(QSlider.TickPosition.TicksBelow)
        self._lbl_fps_val = QLabel("5")
        self._slider_fps.valueChanged.connect(
            lambda v: self._lbl_fps_val.setText(str(v))
        )
        fps_row = QHBoxLayout()
        fps_row.addWidget(lbl_fps)
        fps_row.addWidget(self._slider_fps, 1)
        fps_row.addWidget(self._lbl_fps_val)
        ctrl_layout.addLayout(fps_row)

        lbl_fps_hint = QLabel("↑ Lower = faster  |  Higher = more accurate")
        lbl_fps_hint.setStyleSheet("color: #666; font-size: 10px; padding-left: 4px;")
        ctrl_layout.addWidget(lbl_fps_hint)

        # Top-N spinbox (for OpenCV scan ranking)
        lbl_topn = QLabel("Top-N candidates (scan):")
        self._spin_topn = QSpinBox()
        self._spin_topn.setRange(5, 200)
        self._spin_topn.setValue(20)
        self._spin_topn.setToolTip(
            "How many top-scoring OpenCV frames are kept as candidates."
        )
        topn_row = QHBoxLayout()
        topn_row.addWidget(lbl_topn)
        topn_row.addWidget(self._spin_topn)
        ctrl_layout.addLayout(topn_row)

        # Inference count spinbox
        lbl_inf_count = QLabel("Images for YOLO inference:")
        self._spin_inf_count = QSpinBox()
        self._spin_inf_count.setRange(1, 100)
        self._spin_inf_count.setValue(10)
        self._spin_inf_count.setToolTip(
            "Of the Top-N candidates, how many are sent to YOLO for detection.\n"
            "All processed images will be shown in the results gallery."
        )
        inf_row = QHBoxLayout()
        inf_row.addWidget(lbl_inf_count)
        inf_row.addWidget(self._spin_inf_count)
        ctrl_layout.addLayout(inf_row)

        # Model path
        btn_model = QPushButton("🧠  YOLO Model…")
        btn_model.setToolTip("Select weights file (.pt)")
        btn_model.clicked.connect(self._pick_model)
        self._lbl_model = QLabel(f"Model: {self._model_path}")
        self._lbl_model.setStyleSheet("color: #aaa; font-size: 11px;")
        ctrl_layout.addWidget(btn_model)
        ctrl_layout.addWidget(self._lbl_model)

        # ROI button
        btn_roi = QPushButton("✏️  Calibrate ROI (exclusion zone)")
        btn_roi.clicked.connect(self._open_roi_dialog)
        ctrl_layout.addWidget(btn_roi)

        ctrl_layout.addStretch()
        top_row.addWidget(ctrl_group, 1)

        root.addLayout(top_row)

        # ---- Action buttons ----
        btn_bar = QHBoxLayout()

        # Scan button
        self._btn_scan = QPushButton("🔍  Scan Video")
        self._btn_scan.setStyleSheet(
            "QPushButton { background-color: #1a8a4a; color: white; "
            "padding: 10px 24px; font-size: 14px; font-weight: bold; "
            "border-radius: 6px; }"
            "QPushButton:hover { background-color: #21a85c; }"
            "QPushButton:disabled { background-color: #444; color: #888; }"
        )
        self._btn_scan.clicked.connect(self._start_scan)
        btn_bar.addWidget(self._btn_scan)

        # Inference button (disabled until scan completes)
        self._btn_inference = QPushButton("🧠  Run YOLO Inference")
        self._btn_inference.setEnabled(False)
        self._btn_inference.setStyleSheet(
            "QPushButton { background-color: #6a3ab5; color: white; "
            "padding: 10px 24px; font-size: 14px; font-weight: bold; "
            "border-radius: 6px; }"
            "QPushButton:hover { background-color: #7d4cc9; }"
            "QPushButton:disabled { background-color: #444; color: #888; }"
        )
        self._btn_inference.clicked.connect(self._start_inference)
        btn_bar.addWidget(self._btn_inference)

        # Cancel button
        self._btn_cancel = QPushButton("⏹  Cancel")
        self._btn_cancel.setEnabled(False)
        self._btn_cancel.setStyleSheet(
            "QPushButton { background-color: #8a1a1a; color: white; "
            "padding: 10px 24px; font-size: 14px; font-weight: bold; "
            "border-radius: 6px; }"
            "QPushButton:hover { background-color: #a82121; }"
            "QPushButton:disabled { background-color: #444; color: #888; }"
        )
        self._btn_cancel.clicked.connect(self._cancel_all)
        btn_bar.addWidget(self._btn_cancel)

        root.addLayout(btn_bar)

        # ---- Progress bar ----
        self._progress = QProgressBar()
        self._progress.setTextVisible(False)
        self._progress.setMaximum(0)  # indeterminate by default
        self._progress.setVisible(False)
        self._progress.setStyleSheet(
            "QProgressBar { border: 1px solid #555; border-radius: 4px; "
            "height: 8px; background: #2b2b2b; }"
            "QProgressBar::chunk { background: qlineargradient("
            "x1:0, y1:0, x2:1, y2:0, stop:0 #42d4f5, stop:1 #1a8a4a); }"
        )
        root.addWidget(self._progress)

        # ---- Middle row: Chart + Preview ----
        mid_row = QHBoxLayout()

        # PyQtGraph chart
        chart_group = QGroupBox("Density Score (Scan)")
        chart_layout = QVBoxLayout(chart_group)
        pg.setConfigOptions(antialias=True)
        self._plot_widget = pg.PlotWidget()
        self._plot_widget.setBackground("#1e1e1e")
        self._plot_widget.setLabel("left", "Score")
        self._plot_widget.setLabel("bottom", "Frame")
        self._plot_widget.showGrid(x=True, y=True, alpha=0.3)
        self._plot_curve = self._plot_widget.plot(
            pen=pg.mkPen(color="#42d4f5", width=2),
        )
        chart_layout.addWidget(self._plot_widget)
        mid_row.addWidget(chart_group, 3)

        # Preview
        preview_group = QGroupBox("Preview")
        preview_layout = QVBoxLayout(preview_group)
        self._lbl_preview = QLabel("No preview")
        self._lbl_preview.setAlignment(Qt.AlignmentFlag.AlignCenter)
        self._lbl_preview.setMinimumSize(320, 200)
        self._lbl_preview.setSizePolicy(
            QSizePolicy.Policy.Expanding, QSizePolicy.Policy.Expanding
        )
        self._lbl_preview.setStyleSheet(
            "background: #1a1a1a; border-radius: 8px; color: #666;"
        )
        preview_layout.addWidget(self._lbl_preview)
        mid_row.addWidget(preview_group, 2)

        root.addLayout(mid_row)

        # ---- Result panel ----
        result_group = QGroupBox("Result — Best Frame (OpenCV Scan)")
        result_layout = QVBoxLayout(result_group)
        self._lbl_result = QLabel("Run a scan to see the result")
        self._lbl_result.setAlignment(Qt.AlignmentFlag.AlignCenter)
        self._lbl_result.setMinimumHeight(260)
        self._lbl_result.setStyleSheet(
            "background: #1a1a1a; border-radius: 8px; color: #666; font-size: 14px;"
        )
        self._lbl_result.setSizePolicy(
            QSizePolicy.Policy.Expanding, QSizePolicy.Policy.Expanding
        )
        result_layout.addWidget(self._lbl_result)
        self._lbl_result_info = QLabel("")
        self._lbl_result_info.setAlignment(Qt.AlignmentFlag.AlignCenter)
        self._lbl_result_info.setStyleSheet(
            "color: #42d4f5; font-size: 16px; font-weight: bold; padding: 6px;"
        )
        result_layout.addWidget(self._lbl_result_info)
        root.addWidget(result_group, 1)

        # ---- Status bar ----
        self._status_bar = QStatusBar()
        self.setStatusBar(self._status_bar)
        self._status_bar.showMessage("Ready.")

    # ------------------------------------------------------------------
    # File selection
    # ------------------------------------------------------------------

    def _browse_file(self) -> None:
        path, _ = QFileDialog.getOpenFileName(
            self,
            "Select Video",
            "",
            "Videos (*.mp4 *.avi *.mkv *.mov *.wmv *.flv);;All (*)",
        )
        if path:
            self._on_file_selected(path)

    def _on_file_selected(self, path: str) -> None:
        self._video_path = path
        name = Path(path).name
        self._lbl_file.setText(f"📎 {name}")
        self._status_bar.showMessage(f"Video loaded: {name}")
        # Reset inference state when a new video is loaded
        self._btn_inference.setEnabled(False)
        self._last_candidates.clear()

    # ------------------------------------------------------------------
    # Model selection
    # ------------------------------------------------------------------

    def _pick_model(self) -> None:
        path, _ = QFileDialog.getOpenFileName(
            self,
            "Select YOLO Model",
            "",
            "PyTorch weights (*.pt);;All (*)",
        )
        if path:
            self._model_path = path
            self._lbl_model.setText(f"Model: {Path(path).name}")

    # ------------------------------------------------------------------
    # ROI calibration
    # ------------------------------------------------------------------

    def _open_roi_dialog(self) -> None:
        if not self._video_path:
            QMessageBox.information(
                self,
                "No Video",
                "Please select a video first to calibrate the ROI.",
            )
            return

        cap = cv2.VideoCapture(self._video_path)
        ok, frame = cap.read()
        cap.release()
        if not ok or frame is None:
            QMessageBox.warning(self, "Error", "Could not read a frame from the video.")
            return

        dlg = ROIDialog(frame, self)
        if dlg.exec() == QDialog.DialogCode.Accepted:
            pts = dlg.polygon_points
            if len(pts) >= 3:
                self._roi_polygon = pts
                self._status_bar.showMessage(
                    f"ROI defined with {len(pts)} vertices."
                )
            else:
                self._roi_polygon = []
                self._status_bar.showMessage("ROI discarded (fewer than 3 points).")

    # ------------------------------------------------------------------
    # Scan lifecycle
    # ------------------------------------------------------------------

    def _start_scan(self) -> None:
        if not self._video_path:
            QMessageBox.information(
                self,
                "No Video",
                "Please select a video file first.",
            )
            return

        # Reset
        self._chart_x.clear()
        self._chart_y.clear()
        self._plot_curve.setData([], [])
        self._last_candidates.clear()
        self._btn_inference.setEnabled(False)

        self._lbl_result.setText("Scanning…")
        self._lbl_result.setPixmap(QPixmap())
        self._lbl_result_info.setText("")

        self._btn_scan.setEnabled(False)
        self._btn_cancel.setEnabled(True)
        self._progress.setVisible(True)
        self._progress.setMaximum(0)

        self._scan_worker = ScanWorker(
            video_path=self._video_path,
            analysis_fps=float(self._slider_fps.value()),
            top_n=self._spin_topn.value(),
            roi_polygon=self._roi_polygon or None,
        )

        self._scan_worker.progress_signal.connect(self._on_progress)
        self._scan_worker.preview_signal.connect(self._on_preview)
        self._scan_worker.status_signal.connect(self._on_status)
        self._scan_worker.scan_done_signal.connect(self._on_scan_done)
        self._scan_worker.error_signal.connect(self._on_error)
        self._scan_worker.finished_signal.connect(self._on_scan_finished)

        self._scan_worker.start()

    # ------------------------------------------------------------------
    # Inference lifecycle
    # ------------------------------------------------------------------

    def _start_inference(self) -> None:
        if not self._last_candidates:
            QMessageBox.information(
                self,
                "No Candidates",
                "Please run a scan first to obtain candidates.",
            )
            return

        # Determine how many candidates to send to YOLO
        inf_count = self._spin_inf_count.value()
        candidates_for_yolo = self._last_candidates[:inf_count]

        self._btn_scan.setEnabled(False)
        self._btn_inference.setEnabled(False)
        self._btn_cancel.setEnabled(True)
        self._progress.setVisible(True)
        self._progress.setMaximum(0)

        # Create & show gallery dialog
        self._gallery_dialog = InferenceResultsDialog(self)
        self._gallery_dialog.show()

        self._inference_worker = InferenceWorker(
            video_path=self._video_path,
            candidates=candidates_for_yolo,
            model_path=self._model_path,
            roi_polygon=self._roi_polygon or None,
        )

        self._inference_worker.status_signal.connect(self._on_status)
        self._inference_worker.candidate_result_signal.connect(
            self._on_candidate_result
        )
        self._inference_worker.result_signal.connect(self._on_inference_result)
        self._inference_worker.error_signal.connect(self._on_error)
        self._inference_worker.finished_signal.connect(self._on_inference_finished)

        self._inference_worker.start()

    # ------------------------------------------------------------------
    # Cancel
    # ------------------------------------------------------------------

    def _cancel_all(self) -> None:
        if self._scan_worker and self._scan_worker.isRunning():
            self._scan_worker.cancel()
        if self._inference_worker and self._inference_worker.isRunning():
            self._inference_worker.cancel()

    # ------------------------------------------------------------------
    # Scan signal slots
    # ------------------------------------------------------------------

    @Slot(int, float)
    def _on_progress(self, frame_idx: int, score: float) -> None:
        self._chart_x.append(frame_idx)
        self._chart_y.append(score)
        self._plot_curve.setData(self._chart_x, self._chart_y)

    @Slot(np.ndarray)
    def _on_preview(self, frame: Frame) -> None:
        lbl = self._lbl_preview
        pix = _ndarray_to_pixmap(frame, max_size=(lbl.width(), lbl.height()))
        self._lbl_preview.setPixmap(pix)

    @Slot(str)
    def _on_status(self, msg: str) -> None:
        self._status_bar.showMessage(msg)

    @Slot(np.ndarray, int, float, list)
    def _on_scan_done(
        self,
        best_frame: Frame,
        best_idx: int,
        best_score: float,
        candidates: list,
    ) -> None:
        """Called when the scan completes — display best frame and enable
        inference button."""
        self._last_candidates = candidates

        # Show the best frame COMPLETE (scaled to fit, not cropped)
        lbl = self._lbl_result
        pix = _ndarray_to_pixmap(best_frame, max_size=(lbl.width(), lbl.height()))
        self._lbl_result.setPixmap(pix)
        self._lbl_result_info.setText(
            f"🔍 Best frame (scan): #{best_idx}  |  "
            f"Score: {best_score:.0f}  |  "
            f"Top {len(candidates)} candidates ready for inference"
        )

        # Enable inference button
        self._btn_inference.setEnabled(True)

    @Slot(str)
    def _on_error(self, msg: str) -> None:
        QMessageBox.critical(self, "Analysis Error", msg)

    @Slot()
    def _on_scan_finished(self) -> None:
        self._btn_scan.setEnabled(True)
        self._btn_cancel.setEnabled(False)
        self._progress.setVisible(False)
        if self._status_bar.currentMessage().startswith("Phase"):
            self._status_bar.showMessage("Scan completed.")

    # ------------------------------------------------------------------
    # Inference signal slots
    # ------------------------------------------------------------------

    @Slot(np.ndarray, int, int, float)
    def _on_candidate_result(
        self,
        annotated: Frame,
        frame_idx: int,
        count: int,
        cv_score: float,
    ) -> None:
        """Receive each individual candidate result and add it to the gallery."""
        if self._gallery_dialog is not None:
            self._gallery_dialog.add_candidate_card(
                annotated, frame_idx, count, cv_score
            )

    @Slot(np.ndarray, int, int)
    def _on_inference_result(self, annotated: Frame, frame_idx: int, count: int) -> None:
        """Receive the final best frame from inference."""
        lbl = self._lbl_result
        pix = _ndarray_to_pixmap(annotated, max_size=(lbl.width(), lbl.height()))
        self._lbl_result.setPixmap(pix)
        self._lbl_result_info.setText(
            f"🏆 Best frame: #{frame_idx}  —  🐟 YOLO detections: {count}"
        )
        # Update gallery summary with final info
        if self._gallery_dialog is not None:
            self._gallery_dialog.set_final_summary(frame_idx, count)

    @Slot()
    def _on_inference_finished(self) -> None:
        self._btn_scan.setEnabled(True)
        self._btn_inference.setEnabled(True)
        self._btn_cancel.setEnabled(False)
        self._progress.setVisible(False)
        if self._status_bar.currentMessage().startswith("Phase"):
            self._status_bar.showMessage("Inference completed.")


# ╔══════════════════════════════════════════════════════════════════════════╗
# ║  Dark palette factory                                                   ║
# ╚══════════════════════════════════════════════════════════════════════════╝


def build_dark_palette() -> QPalette:
    """Return a dark QPalette suitable for the entire application."""
    p = QPalette()
    p.setColor(QPalette.ColorRole.Window, QColor(30, 30, 30))
    p.setColor(QPalette.ColorRole.WindowText, QColor(220, 220, 220))
    p.setColor(QPalette.ColorRole.Base, QColor(22, 22, 22))
    p.setColor(QPalette.ColorRole.AlternateBase, QColor(35, 35, 35))
    p.setColor(QPalette.ColorRole.ToolTipBase, QColor(40, 40, 40))
    p.setColor(QPalette.ColorRole.ToolTipText, QColor(220, 220, 220))
    p.setColor(QPalette.ColorRole.Text, QColor(220, 220, 220))
    p.setColor(QPalette.ColorRole.Button, QColor(45, 45, 45))
    p.setColor(QPalette.ColorRole.ButtonText, QColor(220, 220, 220))
    p.setColor(QPalette.ColorRole.BrightText, QColor(255, 80, 80))
    p.setColor(QPalette.ColorRole.Link, QColor(66, 212, 245))
    p.setColor(QPalette.ColorRole.Highlight, QColor(66, 212, 245))
    p.setColor(QPalette.ColorRole.HighlightedText, QColor(0, 0, 0))
    return p
