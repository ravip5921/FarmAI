from __future__ import annotations

from dataclasses import dataclass

import cv2
import numpy as np

from src.analysis.character_size import estimate_character_size
from src.core.image import DocumentImage
from src.core.stage import PipelineStage


@dataclass
class LineDetectionResult:
    horizontal_mask: np.ndarray
    vertical_mask: np.ndarray
    horizontal_candidate_mask: np.ndarray | None = None
    row_vertical_mask: np.ndarray | None = None


class LineDetectionStage(PipelineStage):
    """Extract horizontal and vertical line masks from a binary image."""

    def __init__(
        self,
        min_line_scale: float = 1.55,
        *,
        min_horizontal_line_length_ratio: float | None = None,
        page_kernel_ratio: float = 1 / 32,
        vertical_line_scale: float | None = None,
    ):
        self.min_line_scale = min_line_scale
        self.min_horizontal_line_length_ratio = min_horizontal_line_length_ratio
        self.page_kernel_ratio = page_kernel_ratio
        self.vertical_line_scale = (
            min_line_scale if vertical_line_scale is None else vertical_line_scale
        )

    def _ensure_binary(self, image: np.ndarray) -> np.ndarray:
        if image.dtype != np.uint8:
            image = (image > 0).astype(np.uint8) * 255
        if image.ndim == 3:
            image = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
        # Use adaptive polarity: keep the sparser foreground mask as line candidates.
        _, binary = cv2.threshold(image, 127, 255, cv2.THRESH_BINARY)
        _, binary_inv = cv2.threshold(image, 127, 255, cv2.THRESH_BINARY_INV)
        fg_ratio = float(np.count_nonzero(binary)) / float(binary.size)
        fg_inv_ratio = float(np.count_nonzero(binary_inv)) / float(binary_inv.size)

        # Table lines are typically sparse relative to the page area.
        if fg_inv_ratio < fg_ratio:
            return binary_inv
        return binary

    def _filter_line_components(
        self,
        mask: np.ndarray,
        *,
        orientation: str,
        min_length: int,
        max_thickness: int,
    ) -> np.ndarray:
        num_labels, labels, stats, _ = cv2.connectedComponentsWithStats(
            mask, connectivity=8
        )
        filtered = np.zeros_like(mask)

        for label in range(1, num_labels):
            w = int(stats[label, cv2.CC_STAT_WIDTH])
            h = int(stats[label, cv2.CC_STAT_HEIGHT])
            if orientation == "horizontal":
                length = w
                thickness = h
            else:
                length = h
                thickness = w

            if length >= min_length and thickness <= max_thickness:
                filtered[labels == label] = 255

        return filtered

    def _kernel_size(self, binary: np.ndarray) -> int:
        report = estimate_character_size(binary, min_area=10)
        char_height = max(1, report.average_height or report.median_height or 10)
        return max(3, int(char_height * self.min_line_scale))

    def _directional_kernel_sizes(
        self, binary: np.ndarray, char_height: int
    ) -> tuple[int, int, int]:
        char_kernel_size = max(3, int(char_height * self.min_line_scale))
        page_kernel_size = max(3, int(round(binary.shape[1] * self.page_kernel_ratio)))
        horizontal_size = max(char_kernel_size, page_kernel_size)
        vertical_reference_size = max(
            max(3, int(char_height * self.vertical_line_scale)),
            max(3, binary.shape[1] // 32),
        )
        vertical_size = max(
            3, int(vertical_reference_size * 0.6), binary.shape[0] // 80
        )
        return horizontal_size, vertical_size, page_kernel_size

    def _close_gaps(
        self, binary: np.ndarray, *, orientation: str, gap: int
    ) -> np.ndarray:
        if gap <= 1:
            return binary

        if orientation == "horizontal":
            kernel = cv2.getStructuringElement(cv2.MORPH_RECT, (gap, 1))
        else:
            kernel = cv2.getStructuringElement(cv2.MORPH_RECT, (1, gap))
        return cv2.morphologyEx(binary, cv2.MORPH_CLOSE, kernel)

    def _hough_vertical_mask(
        self, binary: np.ndarray, min_line_length: int
    ) -> np.ndarray:
        """Recover weak vertical rules using a near-vertical Hough detector."""
        edges = cv2.Canny(binary, 50, 150)
        lines = cv2.HoughLinesP(
            edges,
            1,
            np.pi / 180,
            threshold=45,
            minLineLength=max(10, min_line_length),
            maxLineGap=10,
        )
        mask = np.zeros_like(binary)
        if lines is None:
            return mask

        # OpenCV versions return either (N, 1, 4) or (N, 4) segments.
        for line in np.asarray(lines).reshape(-1, 4):
            x1, y1, x2, y2 = line
            dx = abs(x2 - x1)
            dy = abs(y2 - y1)
            # Keep near-vertical segments only.
            if dy >= max(8, dx * 2):
                cv2.line(mask, (x1, y1), (x2, y2), color=255, thickness=1)

        # Bridge tiny breaks in hand-drawn strokes.
        kernel = cv2.getStructuringElement(cv2.MORPH_RECT, (1, 5))
        mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, kernel)
        return mask

    def _retain_vertical_components_with_crossings(
        self,
        vertical_mask: np.ndarray,
        horizontal_mask: np.ndarray,
        *,
        min_crossings: int,
    ) -> np.ndarray:
        """Keep vertical components that intersect horizontal rules enough times."""
        num_labels, labels, stats, _ = cv2.connectedComponentsWithStats(
            vertical_mask, connectivity=8
        )
        if num_labels <= 1:
            return vertical_mask

        horizontal_hits = cv2.dilate(
            horizontal_mask,
            cv2.getStructuringElement(cv2.MORPH_RECT, (3, 3)),
        )
        _, horizontal_labels, _, _ = cv2.connectedComponentsWithStats(
            horizontal_hits, connectivity=8
        )
        filtered = np.zeros_like(vertical_mask)

        for label in range(1, num_labels):
            component = labels == label
            crossing_labels = np.unique(horizontal_labels[component])
            crossings = sum(1 for crossing in crossing_labels if crossing != 0)
            if crossings >= min_crossings:
                filtered[component] = 255

        return filtered

    def _retain_horizontal_components_with_crossings(
        self,
        horizontal_mask: np.ndarray,
        vertical_mask: np.ndarray,
        *,
        min_crossings: int,
    ) -> np.ndarray:
        """Keep horizontal components that intersect vertical rules enough times."""
        num_labels, labels, stats, _ = cv2.connectedComponentsWithStats(
            horizontal_mask, connectivity=8
        )
        if num_labels <= 1:
            return horizontal_mask

        vertical_hits = cv2.dilate(
            vertical_mask,
            cv2.getStructuringElement(cv2.MORPH_RECT, (3, 7)),
        )
        _, vertical_labels, _, _ = cv2.connectedComponentsWithStats(
            vertical_hits, connectivity=8
        )
        filtered = np.zeros_like(horizontal_mask)

        for label in range(1, num_labels):
            component = labels == label
            crossing_labels = np.unique(vertical_labels[component])
            crossings = sum(1 for crossing in crossing_labels if crossing != 0)
            if crossings >= min_crossings:
                filtered[component] = 255

        return filtered

    def process(self, doc: DocumentImage) -> DocumentImage:
        binary = self._ensure_binary(doc.image)
        report = estimate_character_size(binary, min_area=10)
        char_height = max(1, report.average_height or report.median_height or 10)
        size, vertical_size, page_kernel_size = self._directional_kernel_sizes(
            binary, char_height
        )
        horizontal_gap = max(1, min(max(1, size // 4), max(1, binary.shape[1] // 180)))
        vertical_gap = max(
            1, min(max(1, vertical_size // 2), max(1, binary.shape[0] // 180))
        )

        horizontal_kernel = cv2.getStructuringElement(cv2.MORPH_RECT, (size, 1))
        vertical_kernel = cv2.getStructuringElement(cv2.MORPH_RECT, (1, vertical_size))

        horizontal_source = self._close_gaps(
            binary,
            orientation="horizontal",
            gap=horizontal_gap,
        )
        vertical_source = self._close_gaps(
            binary,
            orientation="vertical",
            gap=vertical_gap,
        )

        horizontal_mask = cv2.morphologyEx(
            horizontal_source, cv2.MORPH_OPEN, horizontal_kernel
        )
        vertical_mask = cv2.morphologyEx(
            vertical_source, cv2.MORPH_OPEN, vertical_kernel
        )

        # Keep only long/thin structures to suppress text blobs.
        # Use character-size-driven thresholds so small/partial tables in large
        # images do not lose all vertical rules.
        # Cap page-relative minima by character-relative maxima to avoid
        # over-pruning true rules on large pages while still rejecting text.
        min_h_length = max(18, min(int(binary.shape[1] * 0.08), int(size * 2.0)))
        if self.min_horizontal_line_length_ratio is not None:
            # Opt-in templates can retain rules in narrow, detached fields.
            # Without them, the crossing checks also remove the field's
            # vertical borders and shrink the detected table span.
            min_h_length = min(
                min_h_length,
                max(
                    3,
                    int(round(binary.shape[1] * self.min_horizontal_line_length_ratio)),
                ),
            )
        min_v_length = max(
            14, min(int(binary.shape[0] * 0.08), int(vertical_size * 3.0))
        )
        max_thickness = max(2, min(24, int(char_height * 2.0)))
        horizontal_mask = self._filter_line_components(
            horizontal_mask,
            orientation="horizontal",
            min_length=min_h_length,
            max_thickness=max_thickness,
        )
        vertical_mask = self._filter_line_components(
            vertical_mask,
            orientation="vertical",
            min_length=min_v_length,
            max_thickness=max_thickness,
        )

        # Fallback for weak/fragmented hand-drawn vertical rules.
        if int(np.count_nonzero(vertical_mask)) == 0:
            fallback_v_size = max(3, int(vertical_size * 0.8))
            fallback_kernel = cv2.getStructuringElement(
                cv2.MORPH_RECT, (1, fallback_v_size)
            )
            fallback_min_v_length = max(14, int(min_v_length * 0.55))
            fallback_v = cv2.morphologyEx(binary, cv2.MORPH_OPEN, fallback_kernel)
            vertical_mask = self._filter_line_components(
                fallback_v,
                orientation="vertical",
                min_length=fallback_min_v_length,
                max_thickness=max_thickness,
            )

        # Additional recovery: merge with Hough near-vertical segments only when
        # morphology result is sparse, then re-filter.
        vertical_count = int(np.count_nonzero(vertical_mask))
        horizontal_count = int(np.count_nonzero(horizontal_mask))
        need_vertical_recovery = vertical_count == 0 or vertical_count < max(
            10, int(0.02 * max(1, horizontal_count))
        )
        if need_vertical_recovery:
            hough_v = self._hough_vertical_mask(
                binary, min_line_length=max(10, int(min_v_length * 0.7))
            )
            if int(np.count_nonzero(hough_v)) > 0:
                vertical_mask = cv2.bitwise_or(vertical_mask, hough_v)
                vertical_mask = self._filter_line_components(
                    vertical_mask,
                    orientation="vertical",
                    min_length=max(10, int(min_v_length * 0.7)),
                    max_thickness=max_thickness,
                )

        horizontal_candidate_mask = horizontal_mask.copy()

        # Final gate: real table vertical rules should cross horizontal rules.
        crossing_threshold = 1 if binary.shape[0] < 200 else 2
        vertical_mask = self._retain_vertical_components_with_crossings(
            vertical_mask,
            horizontal_mask,
            min_crossings=crossing_threshold,
        )
        horizontal_mask = self._retain_horizontal_components_with_crossings(
            horizontal_mask,
            vertical_mask,
            min_crossings=crossing_threshold,
        )
        vertical_mask = self._retain_vertical_components_with_crossings(
            vertical_mask,
            horizontal_mask,
            min_crossings=crossing_threshold,
        )

        metadata = dict(doc.metadata)
        metadata["line_detection"] = {
            "kernel_size": size,
            "vertical_kernel_size": vertical_size,
            "page_kernel_size": page_kernel_size,
            "estimated_char_height": report.average_height,
            "min_h_length": min_h_length,
            "min_v_length": min_v_length,
            "max_thickness": max_thickness,
            "horizontal_gap": horizontal_gap,
            "vertical_gap": vertical_gap,
            "vertical_crossings_min": crossing_threshold,
        }

        result = DocumentImage(binary, metadata)
        result.metadata["horizontal_mask"] = horizontal_mask
        result.metadata["horizontal_candidate_mask"] = horizontal_candidate_mask
        result.metadata["vertical_mask"] = vertical_mask
        return result


def detect_lines(
    binary: np.ndarray,
    min_line_scale: float = 1.7,
    *,
    min_horizontal_line_length_ratio: float | None = None,
    page_kernel_ratio: float = 1 / 32,
    vertical_line_scale: float | None = None,
) -> LineDetectionResult:
    """Convenience function for line extraction without pipeline wiring."""
    doc = DocumentImage(binary)
    stage = LineDetectionStage(
        min_line_scale=min_line_scale,
        min_horizontal_line_length_ratio=min_horizontal_line_length_ratio,
        page_kernel_ratio=page_kernel_ratio,
        vertical_line_scale=vertical_line_scale,
    )
    result = stage.process(doc)
    return LineDetectionResult(
        horizontal_mask=result.metadata["horizontal_mask"],
        vertical_mask=result.metadata["vertical_mask"],
        horizontal_candidate_mask=result.metadata["horizontal_candidate_mask"],
    )
