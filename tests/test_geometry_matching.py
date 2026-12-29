import unittest

from translate_cbz import match_balloon_geometry


class GeometryMatchingTests(unittest.TestCase):
    def test_keeps_only_text_with_a_matching_container(self):
        translations = [
            {"bbox_2d": [100, 100, 200, 200], "translation": "dialogue"},
            {"bbox_2d": [500, 500, 600, 600], "translation": "sound effect"},
        ]
        regions = [
            {
                "kind": "speech_bubble",
                "bbox_2d": [90, 90, 210, 210],
                "bubble_polygon": [[100, 100], [200, 100], [200, 200], [100, 200]],
            },
            {
                "kind": "sound_effect",
                "bbox_2d": [490, 490, 610, 610],
                "bubble_polygon": [[500, 500], [600, 500], [600, 600], [500, 600]],
            },
        ]

        matched, skipped = match_balloon_geometry(translations, regions)

        self.assertEqual(skipped, 1)
        self.assertEqual(len(matched), 1)
        self.assertEqual(matched[0]["translation"], "dialogue")
        self.assertEqual(matched[0]["bbox_2d"], [90, 90, 210, 210])

    def test_requires_polygon_and_does_not_reuse_a_container(self):
        translations = [
            {"bbox_2d": [100, 100, 200, 200], "translation": "first"},
            {"bbox_2d": [100, 100, 200, 200], "translation": "second"},
        ]
        regions = [
            {
                "kind": "speech_bubble",
                "bbox_2d": [90, 90, 210, 210],
                "bubble_polygon": [[100, 100], [200, 100], [200, 200], [100, 200]],
            },
            {"kind": "narrative_caption", "bbox_2d": [90, 90, 210, 210]},
        ]

        matched, skipped = match_balloon_geometry(translations, regions)

        self.assertEqual(len(matched), 1)
        self.assertEqual(skipped, 1)

    def test_matches_technique_labels_without_polygon_but_rejects_sfx(self):
        translations = [
            {
                "kind": "technique_label",
                "bbox_2d": [100, 100, 200, 150],
                "translation": "Distanza zero",
            },
            {
                "kind": "technique_label",
                "bbox_2d": [500, 500, 600, 550],
                "translation": "sound effect",
            },
        ]
        regions = [
            {
                "kind": "technique_label",
                "bbox_2d": [90, 90, 210, 160],
                "bubble_polygon": None,
            },
            {
                "kind": "sound_effect",
                "bbox_2d": [490, 490, 610, 560],
                "bubble_polygon": None,
            },
        ]

        matched, skipped = match_balloon_geometry(translations, regions)

        self.assertEqual(skipped, 1)
        self.assertEqual(len(matched), 1)
        self.assertEqual(matched[0]["kind"], "technique_label")
        self.assertIsNone(matched[0]["bubble_polygon"])


if __name__ == "__main__":
    unittest.main()
