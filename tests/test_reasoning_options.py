import unittest
from unittest.mock import patch

import translate_cbz


class ReasoningOptionsTests(unittest.TestCase):
    def test_translation_and_geometry_can_use_different_efforts(self):
        config = {
            "translation_reasoning_effort": "low",
            "geometry_reasoning_effort": "none",
        }
        with patch.object(translate_cbz, "CONFIG", config):
            translation_options = translate_cbz.reasoning_request_options(
                "translation_reasoning_effort"
            )
            geometry_options = translate_cbz.reasoning_request_options(
                "geometry_reasoning_effort"
            )

        self.assertEqual(
            translation_options,
            {"extra_body": {"reasoning_effort": "low"}},
        )
        self.assertEqual(
            geometry_options,
            {"extra_body": {"reasoning_effort": "none"}},
        )

    def test_missing_task_effort_uses_model_default(self):
        with patch.object(translate_cbz, "CONFIG", {}):
            options = translate_cbz.reasoning_request_options(
                "translation_reasoning_effort"
            )

        self.assertEqual(options, {})

    def test_default_effort_omits_the_provider_option(self):
        with patch.object(
            translate_cbz,
            "CONFIG",
            {"translation_reasoning_effort": "default"},
        ):
            options = translate_cbz.reasoning_request_options(
                "translation_reasoning_effort"
            )

        self.assertEqual(options, {})

    def test_invalid_task_effort_names_the_config_setting(self):
        with patch.object(
            translate_cbz,
            "CONFIG",
            {"geometry_reasoning_effort": "invalid"},
        ):
            with self.assertRaisesRegex(
                ValueError,
                "geometry_reasoning_effort",
            ):
                translate_cbz.reasoning_request_options(
                    "geometry_reasoning_effort"
                )


if __name__ == "__main__":
    unittest.main()
