"""
worker.py — Background QThreads for AquaLens AI's two-step pipeline.

Two independent workers:
  • ScanWorker      — Phase 1 (fast OpenCV scan) + Phase 2 (ranking).
                      Emits the best frame and candidate list when done.
  • InferenceWorker — Phase 3 (YOLO inference on candidates) + Phase 4 (decision).
                      Emits the annotated best frame with fish count.

This separation lets the user view the best-frame candidate *before*
running the heavier YOLO inference step.
"""

from __future__ import annotations

import traceback
from typing import Any

import cv2
import numpy as np
from numpy.typing import NDArray
from PySide6.QtCore import QThread, Signal

from analysis import (
    Mask,
    create_roi_mask,
    estimate_fish_score,
    preprocess_frame,
)


# ---------------------------------------------------------------------------
# Type aliases
# ---------------------------------------------------------------------------
Frame = NDArray[np.uint8]


# ╔══════════════════════════════════════════════════════════════════════════╗
# ║  ScanWorker  —  Phase 1 (fast scan) + Phase 2 (ranking)                ║
# ╚══════════════════════════════════════════════════════════════════════════╝


class ScanWorker(QThread):
    """Scans the video with lightweight OpenCV heuristics and emits the
    best candidate frame together with the ranked candidate list.

    Signals
    -------
    progress_signal(int, float)
        ``(frame_index, fish_score)`` for every sampled frame.
    preview_signal(ndarray)
        Throttled BGR frame for the live preview widget.
    status_signal(str)
        Human-readable status for the status bar.
    scan_done_signal(ndarray, int, float, list)
        ``(best_frame, best_frame_index, best_score, candidates)``
        where *candidates* is a list of ``(frame_idx, score)`` tuples.
    error_signal(str)
        Emitted on unrecoverable errors.
    finished_signal()
        Emitted when the worker finishes (success or error).
    """

    progress_signal = Signal(int, float)
    preview_signal = Signal(np.ndarray)
    status_signal = Signal(str)
    scan_done_signal = Signal(np.ndarray, int, float, list)
    error_signal = Signal(str)
    finished_signal = Signal()

    _PREVIEW_EVERY: int = 5

    def __init__(
        self,
        video_path: str,
        analysis_fps: float = 5.0,
        top_n: int = 20,
        roi_polygon: list[tuple[int, int]] | None = None,
        parent: QThread | None = None,
    ) -> None:
        super().__init__(parent)
        self._video_path = video_path
        self._analysis_fps = max(0.5, analysis_fps)
        self._top_n = max(1, top_n)
        self._roi_polygon = roi_polygon
        self._cancelled = False

    def cancel(self) -> None:
        self._cancelled = True

    # ------------------------------------------------------------------

    def run(self) -> None:
        try:
            self._run_scan()
        except Exception as exc:
            tb = traceback.format_exc()
            self.error_signal.emit(f"{exc}\n\n{tb}")
        finally:
            self.finished_signal.emit()

    def _run_scan(self) -> None:
        cap = cv2.VideoCapture(self._video_path)
        if not cap.isOpened():
            self.error_signal.emit(f"Could not open video:\n{self._video_path}")
            return

        total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
        video_fps = cap.get(cv2.CAP_PROP_FPS) or 30.0

        if total_frames <= 0:
            self.error_signal.emit("The video contains no readable frames.")
            cap.release()
            return

        # Calculate sample step from desired analysis FPS
        sample_step = max(1, round(video_fps / self._analysis_fps))

        width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
        height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
        roi_mask: Mask | None = None
        if self._roi_polygon:
            roi_mask = create_roi_mask((height, width), self._roi_polygon)

        # ======================== PHASE 1 — Fast scan ====================
        self.status_signal.emit(
            f"Phase 1: Fast scan — analyzing 1 of every {sample_step} frames "
            f"(≈{self._analysis_fps:.0f} analysis FPS)…"
        )
        scores: list[tuple[int, float]] = []
        preview_counter = 0

        frame_idx = 0
        while frame_idx < total_frames:
            if self._cancelled:
                cap.release()
                self.status_signal.emit("Scan cancelled.")
                return

            cap.set(cv2.CAP_PROP_POS_FRAMES, frame_idx)
            ok, frame = cap.read()
            if not ok or frame is None:
                frame_idx += sample_step
                continue

            gray = preprocess_frame(frame, roi_mask)
            score = estimate_fish_score(gray)
            scores.append((frame_idx, score))
            self.progress_signal.emit(frame_idx, score)

            preview_counter += 1
            if preview_counter % self._PREVIEW_EVERY == 0:
                self.preview_signal.emit(frame)

            frame_idx += sample_step

        if not scores:
            self.error_signal.emit("No scores were obtained from the video.")
            cap.release()
            return

        # ======================== PHASE 2 — Ranking ======================
        self.status_signal.emit("Phase 2: Selecting best candidates…")
        scores.sort(key=lambda t: t[1], reverse=True)
        candidates = scores[: self._top_n]

        best_idx, best_score = candidates[0]

        # Read the best frame
        cap.set(cv2.CAP_PROP_POS_FRAMES, best_idx)
        ok, best_frame = cap.read()
        cap.release()

        if not ok or best_frame is None:
            self.error_signal.emit("Could not read the best frame from the video.")
            return

        self.status_signal.emit(
            f"Scan complete — Best frame: #{best_idx}  |  Score: {best_score:.0f}"
        )
        self.scan_done_signal.emit(best_frame, best_idx, best_score, candidates)


# ╔══════════════════════════════════════════════════════════════════════════╗
# ║  InferenceWorker  —  Phase 3 (YOLO) + Phase 4 (decision)               ║
# ╚══════════════════════════════════════════════════════════════════════════╝


class InferenceWorker(QThread):
    """Runs YOLO inference on pre-selected candidate frames and emits
    individual + final results.

    Signals
    -------
    status_signal(str)
        Human-readable status for the status bar.
    candidate_result_signal(ndarray, int, int, float)
        ``(annotated_frame, frame_index, fish_count, opencv_score)``
        emitted for **every** candidate as it is processed.
    result_signal(ndarray, int, int)
        ``(annotated_best_frame, best_frame_index, fish_count)``
        emitted once at the end with the single best frame.
    error_signal(str)
        Emitted on unrecoverable errors.
    finished_signal()
        Emitted when the worker finishes.
    """

    status_signal = Signal(str)
    candidate_result_signal = Signal(np.ndarray, int, int, float)  # per-candidate
    result_signal = Signal(np.ndarray, int, int)  # final best
    error_signal = Signal(str)
    finished_signal = Signal()

    def __init__(
        self,
        video_path: str,
        candidates: list[tuple[int, float]],
        model_path: str = "yolov8n.pt",
        target_classes: list[int] | None = None,
        roi_polygon: list[tuple[int, int]] | None = None,
        confidence_threshold: float = 0.25,
        parent: QThread | None = None,
    ) -> None:
        super().__init__(parent)
        self._video_path = video_path
        self._candidates = candidates
        self._model_path = model_path
        self._target_classes = target_classes
        self._roi_polygon = roi_polygon
        self._confidence_threshold = confidence_threshold
        self._cancelled = False

    def cancel(self) -> None:
        self._cancelled = True

    # ------------------------------------------------------------------

    def run(self) -> None:
        try:
            self._run_inference()
        except Exception as exc:
            tb = traceback.format_exc()
            self.error_signal.emit(f"{exc}\n\n{tb}")
        finally:
            self.finished_signal.emit()

    def _run_inference(self) -> None:
        cap = cv2.VideoCapture(self._video_path)
        if not cap.isOpened():
            self.error_signal.emit(f"Could not open video:\n{self._video_path}")
            return

        width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
        height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
        roi_mask: Mask | None = None
        if self._roi_polygon:
            roi_mask = create_roi_mask((height, width), self._roi_polygon)

        # ======================== PHASE 3 — YOLO inference ===============
        self.status_signal.emit("Phase 3: Loading YOLO model…")

        try:
            from ultralytics import YOLO
            model = YOLO(self._model_path)
        except Exception as exc:
            self.error_signal.emit(
                f"Error loading YOLO model ({self._model_path}):\n{exc}"
            )
            cap.release()
            return

        best_frame: Frame | None = None
        best_count = -1
        best_index = self._candidates[0][0]
        annotated_best: Frame | None = None

        for i, (fidx, cv_score) in enumerate(self._candidates):
            if self._cancelled:
                cap.release()
                self.status_signal.emit("Inference cancelled.")
                return

            cap.set(cv2.CAP_PROP_POS_FRAMES, fidx)
            ok, frame = cap.read()
            if not ok or frame is None:
                continue

            if roi_mask is not None:
                frame_masked = cv2.bitwise_and(frame, frame, mask=roi_mask)
            else:
                frame_masked = frame

            results = model.predict(
                frame_masked,
                conf=self._confidence_threshold,
                verbose=False,
            )

            count = 0
            for r in results:
                boxes = r.boxes
                if boxes is None:
                    continue
                if self._target_classes is not None:
                    cls_tensor = boxes.cls
                    count += sum(
                        1 for c in cls_tensor
                        if int(c.item()) in self._target_classes
                    )
                else:
                    count += len(boxes)

            self.status_signal.emit(
                f"Phase 3: Candidate {i + 1}/{len(self._candidates)} "
                f"— {count} detections"
            )

            # Build annotated image for this candidate
            annotated = results[0].plot() if results else frame.copy()

            # Emit individual candidate result
            self.candidate_result_signal.emit(annotated, fidx, count, cv_score)

            if count > best_count:
                best_count = count
                best_index = fidx
                best_frame = frame.copy()
                annotated_best = annotated

        cap.release()

        # ======================== PHASE 4 — Decision =====================
        self.status_signal.emit("Phase 4: Final result ready.")
        if annotated_best is not None:
            self.result_signal.emit(annotated_best, best_index, best_count)
        elif best_frame is not None:
            self.result_signal.emit(best_frame, best_index, best_count)
        else:
            self.error_signal.emit("No valid frames were obtained during inference.")
