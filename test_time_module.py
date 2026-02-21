"""Unit tests for Assignment24 time.py utilities.

This module uses unittest and IsolatedAsyncioTestCase, with explicit edge-case
coverage for Unicode text, very large numeric strings, and infinity values.
"""

import asyncio
import datetime
import importlib.util
import pathlib
import unittest
from unittest.mock import AsyncMock, patch


def load_module_under_test():
    """Load local time.py as a module without name collision with stdlib time."""
    import python_utils  # noqa: F401  # dependency required by time.py

    target = pathlib.Path(__file__).with_name("time.py")
    spec = importlib.util.spec_from_file_location("assignment_time", target)
    module = importlib.util.module_from_spec(spec)
    assert spec.loader is not None
    spec.loader.exec_module(module)
    return module


mod = load_module_under_test()


class TestTimeUtilities(unittest.TestCase):
    """Synchronous utility function coverage."""

    def test_timedelta_to_seconds_with_fraction(self):
        """Convert days, seconds, and microseconds to fractional seconds."""
        delta = datetime.timedelta(days=1, seconds=1, microseconds=5)
        self.assertEqual(mod.timedelta_to_seconds(delta), 86401.000005)

    def test_delta_to_seconds_accepts_supported_types(self):
        """Accept int, float, and timedelta input for second conversion."""
        self.assertEqual(mod.delta_to_seconds(5), 5)
        self.assertEqual(mod.delta_to_seconds(2.5), 2.5)
        self.assertEqual(
            mod.delta_to_seconds(datetime.timedelta(seconds=2, microseconds=2)),
            2.000002,
        )

    def test_delta_to_seconds_rejects_non_numeric_unicode_text(self):
        """Reject unsupported Unicode string input type."""
        with self.assertRaises(TypeError):
            mod.delta_to_seconds("\u4e2d\u6587")

    def test_delta_to_seconds_or_none(self):
        """Return None for None input and convert numeric values."""
        self.assertIsNone(mod.delta_to_seconds_or_none(None))
        self.assertEqual(mod.delta_to_seconds_or_none(3), 3)

    def test_format_time_basic_supported_types(self):
        """Format string, float, timedelta, and date values."""
        self.assertEqual(mod.format_time("1"), "0:00:01")
        self.assertEqual(mod.format_time(1.234), "0:00:01")
        self.assertEqual(mod.format_time(datetime.timedelta(seconds=3661)), "1:01:01")
        self.assertEqual(mod.format_time(datetime.date(2000, 1, 2)), "2000-01-02")

    def test_format_time_precision_truncation(self):
        """Truncate formatted timedelta based on configured precision."""
        result = mod.format_time(
            datetime.timedelta(seconds=12.9),
            precision=datetime.timedelta(seconds=5),
        )
        self.assertEqual(result, "0:00:10")

    def test_format_time_infinity_inputs_return_placeholder(self):
        """Handle positive/negative infinity by returning placeholder time."""
        self.assertEqual(mod.format_time(float("inf")), "--:--:--")
        self.assertEqual(mod.format_time(float("-inf")), "--:--:--")

    def test_format_time_very_long_numeric_string_input(self):
        """Handle huge numeric string that overflows float conversion logic."""
        long_numeric_text = "9" * 10000
        self.assertEqual(mod.format_time(long_numeric_text), "--:--:--")

    def test_format_time_invalid_unicode_string_raises_value_error(self):
        """Raise ValueError for non-numeric Unicode text input."""
        with self.assertRaises(ValueError):
            mod.format_time("\u0639\u0631\u0628\u064a")

    def test_format_time_unknown_type_raises_type_error(self):
        """Raise TypeError for unsupported object type."""
        with self.assertRaises(TypeError):
            mod.format_time(object())

    def test_to_iterable_callable_and_value(self):
        """Resolve direct iterable and callable-based iterable."""
        self.assertEqual(list(mod._to_iterable(lambda: [1, 2])), [1, 2])
        self.assertEqual(list(mod._to_iterable([3, 4])), [3, 4])

    def test_timeout_generator_respects_timeout_multiplier_and_cap(self):
        """Apply interval growth with multiplier and maximum interval cap."""
        perf_counter_values = [0.0, 0.1, 0.2, 0.3]
        with patch.object(mod.time, "perf_counter", side_effect=perf_counter_values):
            with patch.object(mod.time, "sleep") as sleep_mock:
                output = list(
                    mod.timeout_generator(
                        timeout=0.25,
                        interval=0.1,
                        iterable=[1, 2, 3, 4],
                        interval_multiplier=2.0,
                        maximum_interval=0.15,
                    )
                )

        self.assertEqual(output, [1, 2, 3])
        sleep_calls = [call.args[0] for call in sleep_mock.call_args_list]
        self.assertEqual(sleep_calls, [0.1, 0.15])

    def test_timeout_generator_accepts_unicode_iterable_items(self):
        """Yield Unicode items (Chinese/Arabic) correctly within timeout."""
        perf_counter_values = [0.0, 10.0]
        with patch.object(mod.time, "perf_counter", side_effect=perf_counter_values):
            with patch.object(mod.time, "sleep"):
                output = list(
                    mod.timeout_generator(
                        timeout=1,
                        interval=0,
                        iterable=["\u4e2d\u6587", "\u0639\u0631\u0628\u064a"],
                    )
                )
        self.assertEqual(output, ["\u4e2d\u6587"])


class TestAsyncTimeUtilities(unittest.IsolatedAsyncioTestCase):
    """Asynchronous utility function coverage."""

    async def test_aio_timeout_generator_with_unicode_items_and_interval_cap(self):
        """Async timeout generator should support Unicode and interval capping."""

        async def source():
            for item in ["\u4e2d", "\u0639", "x", "y"]:
                yield item

        perf_counter_values = [0.0, 0.1, 0.2, 0.3]
        with patch.object(mod.time, "perf_counter", side_effect=perf_counter_values):
            with patch.object(mod.asyncio, "sleep", new_callable=AsyncMock) as sleep_mock:
                output = [
                    item
                    async for item in mod.aio_timeout_generator(
                        timeout=0.25,
                        interval=0.1,
                        iterable=source(),
                        interval_multiplier=2.0,
                        maximum_interval=0.15,
                    )
                ]

        self.assertEqual(output, ["\u4e2d", "\u0639", "x"])
        sleep_calls = [call.args[0] for call in sleep_mock.await_args_list]
        self.assertEqual(sleep_calls, [0.1, 0.15])

    async def test_aio_generator_timeout_detector_calls_on_timeout(self):
        """Invoke on_timeout callback when per-yield timeout is exceeded."""

        async def slow_generator():
            await asyncio.sleep(0.05)
            yield 1

        on_timeout = AsyncMock()

        output = [
            item
            async for item in mod.aio_generator_timeout_detector(
                generator=slow_generator(),
                timeout=0.001,
                on_timeout=on_timeout,
                marker="sentinel",
            )
        ]

        self.assertEqual(output, [])
        on_timeout.assert_awaited_once()
        kwargs = on_timeout.await_args.kwargs
        self.assertEqual(kwargs["marker"], "sentinel")

    async def test_aio_generator_timeout_detector_total_timeout_path(self):
        """Trigger timeout via total timeout threshold path."""

        async def source():
            yield 1

        on_timeout = AsyncMock()
        perf_counter_values = [0.0, 0.2]

        with patch.object(mod.time, "perf_counter", side_effect=perf_counter_values):
            output = [
                item
                async for item in mod.aio_generator_timeout_detector(
                    generator=source(),
                    timeout=None,
                    total_timeout=0.1,
                    on_timeout=on_timeout,
                )
            ]

        self.assertEqual(output, [])
        on_timeout.assert_awaited_once()

    async def test_aio_generator_timeout_detector_ignores_timeout_when_handler_none(self):
        """Silently end iteration when timeout occurs and handler is None."""

        async def slow_generator():
            await asyncio.sleep(0.05)
            yield 1

        output = [
            item
            async for item in mod.aio_generator_timeout_detector(
                generator=slow_generator(),
                timeout=0.001,
                on_timeout=None,
            )
        ]

        self.assertEqual(output, [])

    async def test_aio_generator_timeout_detector_decorator(self):
        """Decorator should wrap async generator and preserve yielded values."""

        @mod.aio_generator_timeout_detector_decorator(timeout=None, on_timeout=None)
        async def wrapped():
            yield "\u4e2d"
            yield "\u0639"

        output = [item async for item in wrapped()]
        self.assertEqual(output, ["\u4e2d", "\u0639"])


if __name__ == "__main__":
    unittest.main(verbosity=2)
