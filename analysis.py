"""
analysis.py — Pure OpenCV helper functions for fast fish-density estimation.

All functions are stateless and fully typed.  They implement the "Phase 1"
heuristics using blob detection and edge density analysis to score frames
based on likely fish presence.
"""

from __future__ import annotations

import cv2
import numpy as np
from numpy.typing import NDArray


# ---------------------------------------------------------------------------
# Type aliases
# ---------------------------------------------------------------------------
Frame = NDArray[np.uint8]       # H×W×3 BGR image
GrayFrame = NDArray[np.uint8]   # H×W single-channel image
Mask = NDArray[np.uint8]        # H×W binary mask (0 or 255)
Polygon = NDArray[np.int32]     # N×1×2 polygon vertices


# ---------------------------------------------------------------------------
# Constants (tuneable defaults)
# ---------------------------------------------------------------------------
_MEDIAN_KSIZE: int = 7          # Median blur kernel size (must be odd)

# Blob detector parameters (matching frame_selector.py)
_BLOB_MIN_AREA: int = 200
_BLOB_MAX_AREA: int = 30000
_BLOB_MIN_CIRCULARITY: float = 0.1
_BLOB_MAX_CIRCULARITY: float = 0.9
_BLOB_MIN_CONVEXITY: float = 0.3
_BLOB_MIN_INERTIA_RATIO: float = 0.1  # Elongated shapes

# Edge detection parameters
_CANNY_THRESHOLD1: int = 50
_CANNY_THRESHOLD2: int = 150

# Scoring weights
_WEIGHT_BLOB_COUNT: float = 1.0
_WEIGHT_EDGE_DENSITY: float = 1.0
# Scale factor to make edge_density comparable to blob_count
_EDGE_DENSITY_SCALE: float = 100.0


# ---------------------------------------------------------------------------
# Public API
# ---------------------------------------------------------------------------

def create_roi_mask(
    shape: tuple[int, int],
    polygon_points: list[tuple[int, int]],
) -> Mask:
    """Build a binary exclusion mask from a user-drawn polygon.

    Pixels *inside* the polygon are set to **0** (excluded).
    Pixels *outside* are set to **255** (included in analysis).

    Parameters
    ----------
    shape:
        (height, width) of the frame.
    polygon_points:
        List of (x, y) vertices defining the exclusion zone.

    Returns
    -------
    Mask
        Binary mask with the same spatial dimensions as the frame.
    """
    mask: Mask = np.full(shape, 255, dtype=np.uint8)
    if len(polygon_points) < 3:
        return mask  # Not enough points to form a polygon
    pts: Polygon = np.array(polygon_points, dtype=np.int32).reshape((-1, 1, 2))
    cv2.fillPoly(mask, [pts], 0)
    return mask


def preprocess_frame(
    frame: Frame,
    roi_mask: Mask | None = None,
) -> GrayFrame:
    """Convert a BGR frame to a denoised grayscale image, applying an
    optional ROI exclusion mask.

    Parameters
    ----------
    frame:
        Input BGR image (H×W×3).
    roi_mask:
        Optional binary mask.  Pixels with value 0 are zeroed out in the
        result, effectively excluding them from downstream analysis.

    Returns
    -------
    GrayFrame
        Pre-processed single-channel image.
    """
    gray: GrayFrame = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
    gray = cv2.medianBlur(gray, _MEDIAN_KSIZE)
    if roi_mask is not None:
        gray = cv2.bitwise_and(gray, gray, mask=roi_mask)
    return gray


def estimate_fish_score(gray: GrayFrame) -> float:
    """Estimate a "fish suspicion score" from a pre-processed grayscale frame.

    The pipeline uses blob detection and edge density analysis:
        1. Blob detection with SimpleBlobDetector to find fish-like shapes.
        2. Canny edge detection to measure edge density.
        3. Combine blob count and edge density into a final score.

    A higher score means the frame likely contains more (or larger) fish.

    Parameters
    ----------
    gray:
        Pre-processed single-channel image.

    Returns
    -------
    float
        Non-negative suspicion score.
    """
    # === 1. BLOB DETECTION ===
    # Setup SimpleBlobDetector parameters (matching frame_selector.py)
    params = cv2.SimpleBlobDetector_Params()
    params.filterByArea = True
    params.minArea = _BLOB_MIN_AREA
    params.maxArea = _BLOB_MAX_AREA
    params.filterByCircularity = True
    params.minCircularity = _BLOB_MIN_CIRCULARITY
    params.maxCircularity = _BLOB_MAX_CIRCULARITY
    params.filterByConvexity = True
    params.minConvexity = _BLOB_MIN_CONVEXITY
    params.filterByInertia = True
    params.minInertiaRatio = _BLOB_MIN_INERTIA_RATIO  # Elongated shapes

    detector = cv2.SimpleBlobDetector_create(params)

    # Invert for blob detection (detect dark on light)
    gray_inv = cv2.bitwise_not(gray)
    keypoints = detector.detect(gray_inv)
    blob_count = len(keypoints)

    # === 2. EDGE DENSITY ===
    # More fish = more edges in the frame
    edges = cv2.Canny(gray, _CANNY_THRESHOLD1, _CANNY_THRESHOLD2)
    total_pixels = edges.shape[0] * edges.shape[1]
    edge_density = cv2.countNonZero(edges) / total_pixels if total_pixels > 0 else 0.0

    # === 3. COMBINED SCORE ===
    # Scale edge_density to be comparable to blob_count
    score = (blob_count * _WEIGHT_BLOB_COUNT +
             edge_density * _EDGE_DENSITY_SCALE * _WEIGHT_EDGE_DENSITY)

    return score


def draw_score_overlay(
    frame: Frame,
    score: float,
    frame_idx: int,
) -> Frame:
    """Draw the fish-suspicion score on a frame copy (non-destructive).

    Parameters
    ----------
    frame:
        Original BGR frame.
    score:
        Fish suspicion score to display.
    frame_idx:
        Frame index for context.

    Returns
    -------
    Frame
        A copy of the frame with text overlay.
    """
    vis: Frame = frame.copy()
    text = f"Frame {frame_idx}  |  Score: {score:.0f}"
    cv2.putText(
        vis, text, (10, 30),
        cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 255, 255), 2, cv2.LINE_AA,
    )
    return vis
