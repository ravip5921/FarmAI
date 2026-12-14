from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any

import cv2
import numpy as np

from src.core.image import DocumentImage
from src.core.visualization import save_debug
from src.templates import FormTemplate

from .cell_extraction import ExtractedCell, crop_cell, extract_cell_images
from .grid_reconstruction import GridCell, GridStructure, reconstruct_grid
from .intersections import (
    IntersectionDetectionStage,
    IntersectionResult,
    detect_intersections,
)
from .line_detection import LineDetectionResult, LineDetectionStage, detect_lines
from .line_refinement import (
    GridRefinementResult,
    fit_expected_row_positions,
    refine_grid_with_projection_profiles,
)
from .perspective_correction import (
    PerspectiveCorrectionResult,
    correct_table_perspective,
    expand_corners,
    find_table_corners,
    render_perspective_corners,
    warp_image_to_corners,
)
from .template_guidance import TemplateGridResult, apply_template_to_grid


@dataclass
class TablePipelineResult:
    line_detection: LineDetectionResult
    intersections: IntersectionResult
    grid: GridStructure
    grid_refinement: GridRefinementResult | None = None
    template_id: str | None = None
    template_grid: TemplateGridResult | None = None


def _extract_bitmap(bitmap: Any) -> np.ndarray:
    if isinstance(bitmap, DocumentImage):
        return bitmap.image
    return np.asarray(bitmap)


def _resolve_stem(image_name: str | Path | None) -> str:
    if image_name is None:
        return "table"
    return Path(str(image_name)).stem or "table"


def _save_preview(debug_dir: Path, prefix: str, stem: str, image: np.ndarray) -> None:
    save_debug(
        debug_dir / f"{prefix}_{stem}.png", prefix.replace("_", " ").title(), image
    )


def _extend_right_column_boundary(
    image: np.ndarray,
    grid: GridStructure,
    search_ratio: float,
) -> GridStructure:
    """Recover a faint detached right border from the row-bounded ink profile."""
    if search_ratio <= 0 or len(grid.col_coords) < 2 or len(grid.row_coords) < 2:
        return grid

    height, width = image.shape[:2]
    left = min(grid.col_coords)
    right = max(grid.col_coords)
    span = right - left
    search_start = right + 1
    search_end = min(width - 1, right + int(round(span * search_ratio)))
    top = max(0, min(grid.row_coords))
    bottom = min(height, max(grid.row_coords) + 1)
    if span <= 0 or search_end <= search_start or bottom <= top:
        return grid

    foreground = image[top:bottom, search_start : search_end + 1] < 128
    raw_profile = np.count_nonzero(foreground, axis=0)
    profile = raw_profile.astype(np.float64)
    smoothing = max(5, int(round(span / 100)))
    profile = np.convolve(
        profile, np.ones(smoothing, dtype=np.float64) / smoothing, mode="same"
    )
    peaks = [
        index
        for index in range(1, len(profile) - 1)
        if profile[index] >= profile[index - 1]
        and profile[index] > profile[index + 1]
    ]
    if not peaks:
        return grid

    strongest = max(float(profile[index]) for index in peaks)
    credible = [index for index in peaks if profile[index] >= strongest * 0.35]
    if not credible:
        return grid

    smoothed_peak = credible[-1]
    refine_radius = max(1, smoothing // 2)
    refine_left = max(0, smoothed_peak - refine_radius)
    refine_right = min(len(raw_profile), smoothed_peak + refine_radius + 1)
    refined_peak = refine_left + int(np.argmax(raw_profile[refine_left:refine_right]))
    extended_right = search_start + refined_peak
    if extended_right <= right:
        return grid
    return GridStructure(
        row_coords=list(grid.row_coords),
        col_coords=[*grid.col_coords[:-1], extended_right],
        cells=grid.cells,
    )


def render_grid_structure(
    grid: GridStructure, image_shape: tuple[int, int]
) -> np.ndarray:
    """Render reconstructed table cells as a simple black-on-white table map."""
    canvas = np.full(image_shape[:2], 255, dtype=np.uint8)
    for cell in grid.cells:
        x, y, w, h = cell.bbox
        cv2.rectangle(canvas, (x, y), (x + w, y + h), color=0, thickness=1)
    return canvas


def render_grid_overlay(
    image: np.ndarray,
    grid: GridStructure,
    *,
    color: tuple[int, int, int] = (0, 0, 255),
    thickness: int = 2,
    alpha: float = 0.75,
) -> np.ndarray:
    """Draw the reconstructed table cells over an image for visual inspection."""
    if image.ndim == 2:
        base = cv2.cvtColor(image, cv2.COLOR_GRAY2BGR)
    elif image.ndim == 3:
        base = image.copy()
    else:
        raise ValueError("render_grid_overlay expects a 2D or 3D image")

    overlay = base.copy()
    max_h, max_w = base.shape[:2]
    line_thickness = max(1, int(thickness))

    for cell in grid.cells:
        x, y, w, h = cell.bbox
        left = int(np.clip(x, 0, max_w - 1))
        top = int(np.clip(y, 0, max_h - 1))
        right = int(np.clip(x + w, 0, max_w - 1))
        bottom = int(np.clip(y + h, 0, max_h - 1))
        cv2.rectangle(
            overlay,
            (left, top),
            (right, bottom),
            color=color,
            thickness=line_thickness,
        )

    blend = float(np.clip(alpha, 0.0, 1.0))
    return cv2.addWeighted(overlay, blend, base, 1.0 - blend, 0.0)


def process_table_image(
    bitmap: Any,
    *,
    image_name: str | Path | None = None,
    debug_dir: Path | None = None,
    save_line_detection: bool = False,
    save_intersections: bool = False,
    template: FormTemplate | None = None,
) -> TablePipelineResult:
    """Run table-structure extraction on a binary bitmap image.

    The input is expected to be the binarized output from preprocessing. The
    function extracts line masks, finds intersections, reconstructs the grid,
    and optionally saves intermediate previews with names prefixed by the step
    name and the source image stem.
    """
    image = _extract_bitmap(bitmap)
    if image.ndim != 2:
        raise ValueError("process_table_image expects a 2D binary bitmap image")

    stem = _resolve_stem(image_name)
    if template is not None and template.use_horizontal_candidates_for_rows:
        # Keep the normal grid pass for stable column boundaries. Nursery's
        # looser horizontal pass only supplies row candidates; its weaker
        # crossings must not shrink the column span.
        line_detection = detect_lines(
            image,
            min_line_scale=1.7,
            min_horizontal_line_length_ratio=template.min_horizontal_line_length_ratio,
            page_kernel_ratio=1 / 32,
            vertical_line_scale=1.7,
        )
        row_line_detection = detect_lines(
            image,
            min_line_scale=template.line_detection_min_scale,
            min_horizontal_line_length_ratio=template.min_horizontal_line_length_ratio,
            page_kernel_ratio=template.line_detection_page_kernel_ratio,
            vertical_line_scale=template.line_detection_vertical_scale,
        )
        line_detection = LineDetectionResult(
            horizontal_mask=line_detection.horizontal_mask,
            vertical_mask=line_detection.vertical_mask,
            horizontal_candidate_mask=row_line_detection.horizontal_candidate_mask,
            row_vertical_mask=row_line_detection.vertical_mask,
        )
    elif template is not None:
        line_detection = detect_lines(
            image,
            min_line_scale=template.line_detection_min_scale,
            min_horizontal_line_length_ratio=template.min_horizontal_line_length_ratio,
            page_kernel_ratio=template.line_detection_page_kernel_ratio,
            vertical_line_scale=template.line_detection_vertical_scale,
        )
    else:
        line_detection = detect_lines(image)
    if debug_dir is not None and save_line_detection:
        debug_dir.mkdir(parents=True, exist_ok=True)
        line_preview = np.hstack(
            [line_detection.horizontal_mask, line_detection.vertical_mask]
        )
        _save_preview(debug_dir, "line_detection", stem, line_preview)
        _save_preview(
            debug_dir, "line_detection_horizontal", stem, line_detection.horizontal_mask
        )
        _save_preview(
            debug_dir, "line_detection_vertical", stem, line_detection.vertical_mask
        )

    intersections = detect_intersections(
        line_detection.horizontal_mask,
        line_detection.vertical_mask,
    )
    if debug_dir is not None and save_intersections:
        debug_dir.mkdir(parents=True, exist_ok=True)
        _save_preview(debug_dir, "intersection", stem, intersections.intersection_mask)

    raw_grid = reconstruct_grid(intersections.centroids, image.shape)
    grid_refinement = refine_grid_with_projection_profiles(
        line_detection.horizontal_mask,
        line_detection.vertical_mask,
        image.shape,
        intersection_centroids=intersections.centroids,
        preserve_header_row=template.preserve_header_row if template else False,
        max_row_gap_ratio=(
            template.max_row_gap_ratio
            if template and not template.use_horizontal_candidates_for_rows
            else 3.25
        ),
    )
    grid = grid_refinement.grid if grid_refinement.grid.cells else raw_grid
    template_grid = None
    if template is not None:
        if (
            template.expected_row_count is not None
            and template.use_horizontal_candidates_for_rows
            and line_detection.horizontal_candidate_mask is not None
        ):
            row_vertical_mask = (
                line_detection.row_vertical_mask
                if line_detection.row_vertical_mask is not None
                else line_detection.vertical_mask
            )
            row_candidates = refine_grid_with_projection_profiles(
                line_detection.horizontal_candidate_mask,
                row_vertical_mask,
                image.shape,
                max_row_gap_ratio=template.max_row_gap_ratio,
            ).row_candidates
            vertical_points = cv2.findNonZero(row_vertical_mask)
            spacing = grid_refinement.estimated_row_spacing
            if vertical_points is not None and spacing > 0:
                vertical_y = vertical_points.reshape(-1, 2)[:, 1]
                # The photographed rules lose crossings at the detached top
                # header. Extend the observed vertical-rule span by two row
                # spacings above and a small fraction below, then snap both
                # ends to horizontal candidates in fit_expected_row_positions.
                row_start = max(0, int(vertical_y.min()) - 2 * spacing)
                row_end = int(vertical_y.max() + round(spacing * 0.2))
                fitted_rows = fit_expected_row_positions(
                    row_candidates,
                    row_count=template.expected_row_count,
                    start=row_start,
                    end=row_end,
                )
                if len(fitted_rows) == template.expected_row_count + 1:
                    grid = GridStructure(
                        row_coords=fitted_rows,
                        col_coords=grid.col_coords,
                        cells=grid.cells,
                    )
        if (
            template.column_right_extension_ratio
            and template.min_horizontal_line_length_ratio is not None
        ):
            grid = _extend_right_column_boundary(
                image,
                grid,
                template.column_right_extension_ratio,
            )
        template_grid = apply_template_to_grid(grid, template, image.shape)
        if template_grid.grid.cells:
            grid = template_grid.grid

    if debug_dir is not None and save_intersections:
        _save_preview(
            debug_dir, "grid_projection", stem, render_grid_structure(grid, image.shape)
        )

    return TablePipelineResult(
        line_detection=line_detection,
        intersections=intersections,
        grid=grid,
        grid_refinement=grid_refinement,
        template_id=template.id if template is not None else None,
        template_grid=template_grid,
    )


__all__ = [
    "GridCell",
    "GridRefinementResult",
    "GridStructure",
    "ExtractedCell",
    "IntersectionDetectionStage",
    "IntersectionResult",
    "LineDetectionResult",
    "LineDetectionStage",
    "PerspectiveCorrectionResult",
    "TablePipelineResult",
    "TemplateGridResult",
    "detect_intersections",
    "detect_lines",
    "expand_corners",
    "find_table_corners",
    "crop_cell",
    "correct_table_perspective",
    "extract_cell_images",
    "refine_grid_with_projection_profiles",
    "process_table_image",
    "render_grid_overlay",
    "render_grid_structure",
    "render_perspective_corners",
    "reconstruct_grid",
    "warp_image_to_corners",
    "apply_template_to_grid",
]
