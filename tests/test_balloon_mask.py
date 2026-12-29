import unittest

from PIL import Image, ImageDraw

from translate_cbz import detect_white_balloon_region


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


if __name__ == "__main__":
    unittest.main()
