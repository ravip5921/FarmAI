from __future__ import annotations

import json
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory

from src.templates import (
    FormTemplate,
    TemplateColumn,
    form_template_from_dict,
    get_template_ids,
    load_template,
)


def _template_data(**overrides):
    data = {
        "id": "sample",
        "table": {"column_widths": [1, 1]},
        "columns": [{"index": 0, "name": "A"}, {"index": 1, "name": "B"}],
    }
    data.update(overrides)
    return data


class TestTemplatesCoverage(unittest.TestCase):
    def test_column_names_are_sorted_by_index(self) -> None:
        template = FormTemplate(
            id="t",
            name="Template",
            description="",
            column_widths=(1.0, 1.0),
            uniform_row_height=False,
            columns=(
                TemplateColumn(index=1, key="b", name="B"),
                TemplateColumn(index=0, key="a", name="A"),
            ),
        )

        self.assertEqual(template.column_names, ["A", "B"])

    def test_template_validation_errors_are_reported(self) -> None:
        with self.assertRaisesRegex(ValueError, "length"):
            form_template_from_dict(_template_data(table={"column_widths": [1]}))
        with self.assertRaisesRegex(ValueError, "positive"):
            form_template_from_dict(_template_data(table={"column_widths": [1, 0]}))
        with self.assertRaisesRegex(ValueError, "contiguous"):
            form_template_from_dict(
                _template_data(
                    table={"column_widths": [1, 1]},
                    columns=[{"index": 0, "name": "A"}, {"index": 2, "name": "B"}],
                )
            )

    def test_horizontal_line_length_ratio_must_be_a_positive_fraction(self) -> None:
        for value in (0, -0.1, 1.1, float("nan")):
            with self.subTest(value=value), self.assertRaisesRegex(ValueError, "ratio"):
                form_template_from_dict(
                    _template_data(
                        table={
                            "column_widths": [1, 1],
                            "min_horizontal_line_length_ratio": value,
                        }
                    )
                )

    def test_preprocessing_max_width_rejects_unusable_image_sizes(self) -> None:
        for value in (-1, 0, 99):
            with (
                self.subTest(value=value),
                self.assertRaisesRegex(ValueError, "max_width must be at least 100"),
            ):
                form_template_from_dict(
                    _template_data(preprocessing={"max_width": value})
                )
        template = form_template_from_dict(
            _template_data(preprocessing={"max_width": 100})
        )
        self.assertEqual(template.preprocessing_max_width, 100)

    def test_binarization_k_requires_a_fraction_strictly_between_zero_and_one(
        self,
    ) -> None:
        for value in (-0.1, 0, 1, 1.1, float("nan"), float("inf")):
            with (
                self.subTest(value=value),
                self.assertRaisesRegex(ValueError, "binarization_k must be in"),
            ):
                form_template_from_dict(
                    _template_data(preprocessing={"binarization_k": value})
                )
        template = form_template_from_dict(
            _template_data(preprocessing={"binarization_k": 0.1})
        )
        self.assertEqual(template.binarization_k, 0.1)

    def test_unknown_template_error_lists_available_choices_when_present(self) -> None:
        with TemporaryDirectory() as tmpdir:
            template_dir = Path(tmpdir)
            (template_dir / "known.json").write_text(
                json.dumps(_template_data(id="known")),
                encoding="utf-8",
            )

            with self.assertRaisesRegex(ValueError, "Available templates: known"):
                load_template("missing", template_dir=template_dir)

        with TemporaryDirectory() as tmpdir:
            with self.assertRaisesRegex(ValueError, "Unknown template 'missing'."):
                load_template("missing", template_dir=Path(tmpdir))

    def test_get_template_ids_returns_empty_for_missing_directory(self) -> None:
        with TemporaryDirectory() as tmpdir:
            missing = Path(tmpdir) / "missing"

            self.assertEqual(get_template_ids(template_dir=missing), [])

    def test_template_table_numeric_options_are_validated(self) -> None:
        invalid_options = (
            ({"max_row_gap_ratio": 3.0}, "max_row_gap_ratio"),
            ({"expected_row_count": 0}, "expected_row_count"),
            ({"line_detection_min_scale": 0}, "line_detection_min_scale"),
            (
                {"line_detection_page_kernel_ratio": 0},
                "line_detection_page_kernel_ratio",
            ),
            ({"line_detection_vertical_scale": 0}, "line_detection_vertical_scale"),
            ({"column_right_extension_ratio": -0.1}, "column_right_extension_ratio"),
        )
        for options, message in invalid_options:
            with (
                self.subTest(options=options),
                self.assertRaisesRegex(ValueError, message),
            ):
                form_template_from_dict(
                    _template_data(table={"column_widths": [1, 1], **options})
                )

    def test_template_optional_table_and_redaction_options_are_loaded(self) -> None:
        template = form_template_from_dict(
            {
                **_template_data(
                    name="Named",
                    description="Details",
                    preprocessing={"max_width": 120, "binarization_k": 0.25},
                    redaction={
                        "follow_curved_borders": True,
                        "follow_column_borders": True,
                    },
                ),
                "table": {
                    "column_widths": [1, 2],
                    "min_horizontal_line_length_ratio": 0.5,
                    "max_row_gap_ratio": 4,
                    "expected_row_count": 2,
                    "line_detection_min_scale": 2,
                    "line_detection_page_kernel_ratio": 0.1,
                    "line_detection_vertical_scale": 3,
                    "use_horizontal_candidates_for_rows": True,
                    "column_right_extension_ratio": 0.2,
                    "preserve_header_row": True,
                    "uniform_row_height": True,
                },
            }
        )
        self.assertEqual(template.name, "Named")
        self.assertEqual(template.description, "Details")
        self.assertEqual(template.expected_row_count, 2)
        self.assertTrue(template.use_horizontal_candidates_for_rows)
        self.assertTrue(template.redaction_follow_curved_borders)
        self.assertTrue(template.redaction_follow_column_borders)


if __name__ == "__main__":
    unittest.main()
