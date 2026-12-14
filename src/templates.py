from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path
from typing import Any

DEFAULT_TEMPLATE_DIR = Path(__file__).resolve().parent.parent / "templates"


@dataclass(frozen=True)
class TemplateColumn:
    index: int
    key: str
    name: str
    value_type: str = "text"
    filter_out: bool = False
    format: str | None = None
    range_min: float | None = None
    range_max: float | None = None
    common_values: tuple[str, ...] = ()


@dataclass(frozen=True)
class FormTemplate:
    id: str
    name: str
    description: str
    column_widths: tuple[float, ...]
    uniform_row_height: bool
    columns: tuple[TemplateColumn, ...]
    preserve_header_row: bool = False
    min_horizontal_line_length_ratio: float | None = None
    max_row_gap_ratio: float = 3.25
    expected_row_count: int | None = None
    line_detection_min_scale: float = 1.7
    line_detection_page_kernel_ratio: float = 1 / 32
    line_detection_vertical_scale: float = 1.7
    use_horizontal_candidates_for_rows: bool = False
    column_right_extension_ratio: float = 0.0
    redaction_follow_column_borders: bool = False
    redaction_follow_curved_borders: bool = False
    preprocessing_max_width: int | None = None
    binarization_k: float = 0.34

    @property
    def filtered_column_indices(self) -> set[int]:
        return {column.index for column in self.columns if column.filter_out}

    @property
    def column_names(self) -> list[str]:
        return [
            column.name for column in sorted(self.columns, key=lambda item: item.index)
        ]

    @property
    def column_keys(self) -> list[str]:
        return [
            column.key for column in sorted(self.columns, key=lambda item: item.index)
        ]

    def indices_for_column_names(self, names: set[str]) -> set[int]:
        normalized = {_normalize_name(name) for name in names if _normalize_name(name)}
        return {
            column.index
            for column in self.columns
            if _normalize_name(column.name) in normalized
            or _normalize_name(column.key) in normalized
        }


def _normalize_name(value: str) -> str:
    return " ".join(value.casefold().replace("_", " ").split())


def _column_from_dict(data: dict[str, Any]) -> TemplateColumn:
    value_range = data.get("range") or {}
    return TemplateColumn(
        index=int(data["index"]),
        key=str(data.get("key") or data["name"]),
        name=str(data["name"]),
        value_type=str(data.get("value_type", "text")),
        filter_out=bool(data.get("filter_out", False)),
        format=data.get("format"),
        range_min=(float(value_range["min"]) if "min" in value_range else None),
        range_max=(float(value_range["max"]) if "max" in value_range else None),
        common_values=tuple(str(value) for value in data.get("common_values", [])),
    )


def form_template_from_dict(data: dict[str, Any]) -> FormTemplate:
    table = data.get("table") or {}
    columns = tuple(
        sorted(
            (_column_from_dict(column) for column in data.get("columns", [])),
            key=lambda column: column.index,
        )
    )
    column_widths = tuple(float(width) for width in table.get("column_widths", []))
    if len(column_widths) != len(columns):
        raise ValueError(
            "Template column_widths length must match the number of columns"
        )
    if any(width <= 0 for width in column_widths):
        raise ValueError("Template column_widths must all be positive")

    expected_indices = list(range(len(columns)))
    actual_indices = [column.index for column in columns]
    if actual_indices != expected_indices:
        raise ValueError("Template column indices must be contiguous from 0")

    line_length_ratio = table.get("min_horizontal_line_length_ratio")
    if line_length_ratio is not None:
        line_length_ratio = float(line_length_ratio)
        if not 0 < line_length_ratio <= 1:
            raise ValueError(
                "Template min_horizontal_line_length_ratio must be in (0, 1]"
            )

    max_row_gap_ratio = float(table.get("max_row_gap_ratio", 3.25))
    if max_row_gap_ratio < 3.25:
        raise ValueError("Template max_row_gap_ratio must be at least 3.25")
    expected_row_count = table.get("expected_row_count")
    if expected_row_count is not None:
        expected_row_count = int(expected_row_count)
        if expected_row_count < 1:
            raise ValueError("Template expected_row_count must be positive")
    line_detection_min_scale = float(table.get("line_detection_min_scale", 1.7))
    if line_detection_min_scale <= 0:
        raise ValueError("Template line_detection_min_scale must be positive")
    line_detection_page_kernel_ratio = float(
        table.get("line_detection_page_kernel_ratio", 1 / 32)
    )
    if not 0 < line_detection_page_kernel_ratio <= 1:
        raise ValueError(
            "Template line_detection_page_kernel_ratio must be in (0, 1]"
        )
    line_detection_vertical_scale = float(
        table.get("line_detection_vertical_scale", line_detection_min_scale)
    )
    if line_detection_vertical_scale <= 0:
        raise ValueError("Template line_detection_vertical_scale must be positive")
    column_right_extension_ratio = float(
        table.get("column_right_extension_ratio", 0.0)
    )
    if not 0 <= column_right_extension_ratio <= 0.25:
        raise ValueError("Template column_right_extension_ratio must be in [0, 0.25]")

    preprocessing = data.get("preprocessing") or {}
    max_width = preprocessing.get("max_width")
    if max_width is not None:
        max_width = int(max_width)
        if max_width < 100:
            raise ValueError("Template preprocessing max_width must be at least 100")
    binarization_k = float(preprocessing.get("binarization_k", 0.34))
    if not 0 < binarization_k < 1:
        raise ValueError("Template binarization_k must be in (0, 1)")

    return FormTemplate(
        id=str(data["id"]),
        name=str(data.get("name", data["id"])),
        description=str(data.get("description", "")),
        column_widths=column_widths,
        uniform_row_height=bool(table.get("uniform_row_height", False)),
        columns=columns,
        preserve_header_row=bool(table.get("preserve_header_row", False)),
        min_horizontal_line_length_ratio=line_length_ratio,
        max_row_gap_ratio=max_row_gap_ratio,
        expected_row_count=expected_row_count,
        line_detection_min_scale=line_detection_min_scale,
        line_detection_page_kernel_ratio=line_detection_page_kernel_ratio,
        line_detection_vertical_scale=line_detection_vertical_scale,
        use_horizontal_candidates_for_rows=bool(
            table.get("use_horizontal_candidates_for_rows", False)
        ),
        column_right_extension_ratio=column_right_extension_ratio,
        preprocessing_max_width=max_width,
        binarization_k=binarization_k,
        redaction_follow_curved_borders=bool(
            (data.get("redaction") or {}).get("follow_curved_borders", False)
        ),
        redaction_follow_column_borders=bool(
            (data.get("redaction") or {}).get("follow_column_borders", False)
        ),
    )


def load_template(
    template_id: str,
    *,
    template_dir: Path = DEFAULT_TEMPLATE_DIR,
) -> FormTemplate:
    path = template_dir / f"{template_id}.json"
    if not path.exists():
        choices = ", ".join(get_template_ids(template_dir=template_dir))
        suffix = f" Available templates: {choices}" if choices else ""
        raise ValueError(f"Unknown template '{template_id}'.{suffix}")

    with path.open("r", encoding="utf-8") as file:
        data = json.load(file)
    return form_template_from_dict(data)


def get_template_ids(*, template_dir: Path = DEFAULT_TEMPLATE_DIR) -> list[str]:
    if not template_dir.exists():
        return []
    return sorted(path.stem for path in template_dir.glob("*.json"))
