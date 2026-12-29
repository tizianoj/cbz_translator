import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

from PIL import Image

import translate_cbz


def response_with_content(content):
    return SimpleNamespace(
        choices=[SimpleNamespace(message=SimpleNamespace(content=content))]
    )


class GeometryFirstTests(unittest.TestCase):
    def create_input_image(self, directory):
        image_path = Path(directory) / "page.jpg"
        Image.new("RGB", (4, 4), "white").save(image_path)
        return image_path

    def image_preprocessing_patches(self):
        return (
            patch.object(
                translate_cbz,
                "resize_for_ipad",
                return_value=Image.new("RGB", (32, 32), "white"),
            ),
            patch.object(
                translate_cbz,
                "encode_for_vlm",
                return_value=("encoded-image", (0, 0, 1000, 1000)),
            ),
        )

    def test_skips_translation_when_geometry_finds_no_regions(self):
        with tempfile.TemporaryDirectory() as directory:
            input_path = self.create_input_image(directory)
            output_path = Path(directory) / "translated.jpg"
            resize_patch, encode_patch = self.image_preprocessing_patches()
            with (
                patch.object(translate_cbz, "GEOMETRY_PROMPT", "geometry prompt"),
                resize_patch,
                encode_patch,
                patch.object(
                    translate_cbz,
                    "detect_balloon_geometry",
                    return_value=[],
                ) as detect_geometry,
                patch.object(
                    translate_cbz,
                    "chat_completion_with_timeout",
                ) as request,
            ):
                translate_cbz.process_image(input_path, output_path)

            detect_geometry.assert_called_once_with("encoded-image")
            request.assert_not_called()
            self.assertTrue(output_path.is_file())

    def test_runs_geometry_before_translation_when_regions_are_found(self):
        events = []

        def detect_geometry(_image):
            events.append("geometry")
            return [{"kind": "speech_bubble"}]

        def request(operation, **_options):
            events.append(operation)
            return response_with_content("[]")

        with tempfile.TemporaryDirectory() as directory:
            input_path = self.create_input_image(directory)
            output_path = Path(directory) / "translated.jpg"
            resize_patch, encode_patch = self.image_preprocessing_patches()
            with (
                patch.object(translate_cbz, "GEOMETRY_PROMPT", "geometry prompt"),
                resize_patch,
                encode_patch,
                patch.object(
                    translate_cbz,
                    "detect_balloon_geometry",
                    side_effect=detect_geometry,
                ),
                patch.object(
                    translate_cbz,
                    "chat_completion_with_timeout",
                    side_effect=request,
                ),
            ):
                translate_cbz.process_image(input_path, output_path)
                self.assertTrue(output_path.is_file())

        self.assertEqual(events, ["geometry", "Translation"])

    def test_keeps_translation_only_when_geometry_is_disabled(self):
        events = []

        def request(operation, **_options):
            events.append(operation)
            return response_with_content("[]")

        with tempfile.TemporaryDirectory() as directory:
            input_path = self.create_input_image(directory)
            output_path = Path(directory) / "translated.jpg"
            resize_patch, encode_patch = self.image_preprocessing_patches()
            with (
                patch.object(translate_cbz, "GEOMETRY_PROMPT", None),
                resize_patch,
                encode_patch,
                patch.object(
                    translate_cbz,
                    "detect_balloon_geometry",
                ) as detect_geometry,
                patch.object(
                    translate_cbz,
                    "chat_completion_with_timeout",
                    side_effect=request,
                ),
            ):
                translate_cbz.process_image(input_path, output_path)
                self.assertTrue(output_path.is_file())

        self.assertEqual(events, ["Translation"])
        detect_geometry.assert_not_called()


if __name__ == "__main__":
    unittest.main()
