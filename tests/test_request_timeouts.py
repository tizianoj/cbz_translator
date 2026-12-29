import unittest
from unittest.mock import patch

from openai import APITimeoutError

import translate_cbz


class SimulatedAPITimeout(APITimeoutError):
    def __init__(self):
        Exception.__init__(self, "simulated timeout")


class RequestTimeoutTests(unittest.TestCase):
    def setUp(self):
        self.completions = translate_cbz.client.chat.completions

    def test_increases_timeout_after_each_timeout(self):
        expected_response = object()
        with (
            patch.object(
                self.completions,
                "create",
                side_effect=[
                    SimulatedAPITimeout(),
                    SimulatedAPITimeout(),
                    expected_response,
                ],
            ) as create,
            patch.object(translate_cbz, "REQUEST_TIMEOUT_SECONDS", 5),
            patch.object(translate_cbz, "REQUEST_TIMEOUT_INCREMENT_SECONDS", 5),
            patch.object(translate_cbz, "MAX_TIMEOUT_RETRIES", 2),
        ):
            response = translate_cbz.chat_completion_with_timeout(
                "test request",
                model="test-model",
            )

        self.assertIs(response, expected_response)
        self.assertEqual(
            [call.kwargs["timeout"] for call in create.call_args_list],
            [5, 10, 15],
        )

    def test_raises_after_configured_retry_limit(self):
        with (
            patch.object(
                self.completions,
                "create",
                side_effect=SimulatedAPITimeout(),
            ) as create,
            patch.object(translate_cbz, "REQUEST_TIMEOUT_SECONDS", 5),
            patch.object(translate_cbz, "REQUEST_TIMEOUT_INCREMENT_SECONDS", 5),
            patch.object(translate_cbz, "MAX_TIMEOUT_RETRIES", 2),
        ):
            with self.assertRaisesRegex(
                TimeoutError,
                "test request timed out after 3 attempt",
            ):
                translate_cbz.chat_completion_with_timeout(
                    "test request",
                    model="test-model",
                )

        self.assertEqual(create.call_count, 3)
        self.assertEqual(
            [call.kwargs["timeout"] for call in create.call_args_list],
            [5, 10, 15],
        )

    def test_does_not_retry_non_timeout_errors(self):
        with patch.object(
            self.completions,
            "create",
            side_effect=ValueError("invalid request"),
        ) as create:
            with self.assertRaisesRegex(ValueError, "invalid request"):
                translate_cbz.chat_completion_with_timeout(
                    "test request",
                    model="test-model",
                )

        create.assert_called_once()


if __name__ == "__main__":
    unittest.main()
