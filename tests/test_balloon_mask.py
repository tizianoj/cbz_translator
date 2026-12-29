import unittest

from PIL import Image, ImageDraw

from translate_cbz import (
    create_oval_label_mask,
    detect_white_balloon_region,
    mask_centroid,
    text_font_scale,
)


class BalloonMaskTests(unittest.TestCase):
    def test_accepts_a_balloon_closed_by_the_page_edge(self):
        image = Image.new("RGB", (100, 100), (128, 128, 128))
        draw = ImageDraw.Draw(image)
        draw.rectangle((0, 20, 55, 80), fill="white")
        draw.line((0, 20, 55, 20), fill="black", width=3)
        draw.line((55, 20, 55, 80), fill="black", width=3)
        draw.line((0, 80, 55, 80), fill="black", width=3)
        draw.rectangle((14, 42, 19, 56), fill="black")

        region = detect_white_balloon_region(image, (8, 30, 35, 70))

        self.assertIsNotNone(region)
        self.assertEqual(region[0], 0)
        self.assertEqual(region[4].getbbox()[0], 0)
        self.assertEqual(region[4].getpixel((17 - region[0], 49 - region[1])), 255)

    def test_padding_keeps_the_far_border_inside_the_crop(self):
        image = Image.new("RGB", (120, 120), (128, 128, 128))
        draw = ImageDraw.Draw(image)
        draw.rectangle((10, 0, 90, 88), fill="white")
        draw.line((10, 0, 10, 88), fill="black", width=3)
        draw.line((90, 0, 90, 88), fill="black", width=3)
        draw.line((10, 88, 90, 88), fill="black", width=3)

        region = detect_white_balloon_region(image, (30, 20, 74, 64))

        self.assertIsNotNone(region)
        self.assertLess(region[1] + region[4].getbbox()[3], region[3])

    def test_rejects_a_component_open_to_the_crop_interior(self):
        image = Image.new("RGB", (160, 140), "white")
        draw = ImageDraw.Draw(image)
        draw.rectangle((30, 30, 110, 110), outline="black", width=4)
        draw.rectangle((63, 27, 77, 34), fill="white")

        region = detect_white_balloon_region(image, (50, 50, 95, 95))

        self.assertIsNone(region)

    def test_technique_label_mask_is_oval_with_a_white_center(self):
        x1, y1, x2, y2, mask = create_oval_label_mask((100, 100), (30, 40, 70, 60))

        self.assertEqual((x1, y1, x2, y2), (23, 35, 77, 65))
        self.assertEqual(mask.getpixel((0, 0)), 0)
        self.assertEqual(mask.getpixel((mask.width // 2, mask.height // 2)), 255)
        self.assertEqual(mask.getpixel((7, 5)), 255)
        self.assertEqual(mask.getpixel((46, 24)), 255)

    def test_mask_centroid_ignores_the_shift_from_a_boxy_tail(self):
        mask = Image.new("L", (100, 50), 0)
        draw = ImageDraw.Draw(mask)
        draw.rectangle((10, 10, 70, 40), fill=255)
        draw.rectangle((70, 23, 99, 27), fill=255)

        center_x, center_y = mask_centroid(mask)

        self.assertLess(center_x, 55)
        self.assertAlmostEqual(center_y, 25, delta=1)

    def test_narrower_balloons_get_smaller_text_scale(self):
        narrow_scale = text_font_scale(82, 110)
        rounded_scale = text_font_scale(184, 206)
        wide_scale = text_font_scale(106, 110)

        self.assertLess(narrow_scale, rounded_scale)
        self.assertLess(rounded_scale, wide_scale)


if __name__ == "__main__":
    unittest.main()
