"""Local state layout validation and immutable byte accounting."""

import unittest
from dataclasses import FrozenInstanceError

from memt_sglang.runtime.state.geometry import (
    StateGeometry,
    state_bytes_per_session,
    streaming_window_bytes,
)


class GeometryTests(unittest.TestCase):
    def test_layout_is_an_immutable_copy_preserving_layer_order(self):
        source = {7: [1, 2, 3, 5], 2: (1, 1, 2, 7)}
        geometry = StateGeometry(source)
        source[7][1] = 99
        source[8] = (1,)
        self.assertEqual(tuple(geometry.layer_shapes), (7, 2))
        self.assertEqual(geometry.layer_shapes[7], (1, 2, 3, 5))
        self.assertEqual(geometry.state_bytes, (30 + 14) * 4)
        with self.assertRaises(TypeError):
            geometry.layer_shapes[2] = (1,)
        with self.assertRaises(FrozenInstanceError):
            geometry.layer_shapes = {}

    def test_invalid_geometry_is_rejected(self):
        for value in (
            None,
            [],
            {},
            {-1: (1,)},
            {True: (1,)},
            {"0": (1,)},
            {0: ()},
            {0: 1},
            {0: (0,)},
            {0: (-1,)},
            {0: (True,)},
            {0: (1.5,)},
        ):
            with self.subTest(value=value), self.assertRaises(ValueError):
                StateGeometry(value)

    def test_byte_accounting_uses_python_integers_and_exact_fp32(self):
        self.assertEqual(state_bytes_per_session({0: (2**32, 2**16)}), 2**50)
        self.assertEqual(StateGeometry({0: [1, 2]}), StateGeometry({0: (1, 2)}))

    def test_streaming_window_targets_one_layer_per_stage(self):
        # [1, 4 heads, 8x8] FP32: a 256-byte head page, a 1 KiB layer, and a
        # commit stage that holds the page and its candidate together.
        shapes = {3: (1, 4, 8, 8), 7: (1, 4, 8, 8)}
        window, target = streaming_window_bytes(shapes, 1 << 20, 1)
        self.assertEqual((window, target), (2 << 10, 2 << 10))
        # A budget below twice the layer degrades to the largest legal window
        # while still admitting one commit stage.
        window, target = streaming_window_bytes(shapes, (2 << 10) + 512, 2)
        self.assertEqual((window, target), (512, 2 << 10))
        with self.assertRaises(ValueError):
            streaming_window_bytes(shapes, 400, 1)
        with self.assertRaises(ValueError):
            streaming_window_bytes({0: (2, 4, 8, 8)}, 1 << 20, 1)
