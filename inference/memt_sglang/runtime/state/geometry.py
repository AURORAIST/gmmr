"""Immutable local layer geometry and exact FP32 capacity accounting."""

from collections.abc import Mapping
from dataclasses import dataclass
from math import prod
from types import MappingProxyType

FP32_ITEMSIZE = 4


@dataclass(frozen=True)
class StateGeometry:
    layer_shapes: Mapping[int, tuple[int, ...]]

    def __post_init__(self):
        shapes = self.layer_shapes
        if (
            not isinstance(shapes, Mapping)
            or not shapes
            or any(
                type(layer) is not int
                or layer < 0
                or not isinstance(shape, (tuple, list))
                or not shape
                or any(type(size) is not int or size < 1 for size in shape)
                for layer, shape in shapes.items()
            )
        ):
            raise ValueError(
                "Each memory layer requires a nonnegative ID and positive state shape"
            )
        object.__setattr__(
            self,
            "layer_shapes",
            MappingProxyType({layer: tuple(shape) for layer, shape in shapes.items()}),
        )

    @property
    def state_bytes(self) -> int:
        return sum(prod(shape) * FP32_ITEMSIZE for shape in self.layer_shapes.values())


def streaming_window_bytes(layer_shapes, hbm_bytes, buffers=1):
    """Resolve the residency window that serves one whole layer per stage.

    A commit stage holds a head's authoritative page and its candidate together,
    so the smallest legal window is two head pages and the largest useful one is
    twice the widest layer. Below that target every extra stage costs a fixed
    dispatch cost, so the window is capped by what the HBM budget can hold:
    ``(buffers + 1) * window`` covers the admitted lanes and one materialised
    stage.
    """
    if type(buffers) is not int or buffers not in (1, 2):
        raise ValueError("Streaming uses one or two physical windows")
    layer_bytes = per_head = 0
    for shape in layer_shapes.values():
        if len(shape) != 4 or shape[0] != 1:
            raise ValueError("Paged state expects local layer shape [1,H,K,V]")
        _, heads, key, value = shape
        per_head = max(per_head, key * value * FP32_ITEMSIZE)
        layer_bytes = max(layer_bytes, heads * key * value * FP32_ITEMSIZE)
    floor = 2 * per_head
    capacity = hbm_bytes // (buffers + 1)
    if capacity < floor:
        raise ValueError(
            f"An HBM budget of {hbm_bytes} bytes cannot hold one commit window of "
            f"{floor} bytes at {buffers} lane(s)"
        )
    target = 2 * layer_bytes
    window = min(target, capacity) - min(target, capacity) % floor
    return window or floor, target


def state_bytes_per_session(layer_shapes: Mapping[int, tuple[int, ...]]) -> int:
    """Validate model-provided local state geometry and count its FP32 storage."""
    return StateGeometry(layer_shapes).state_bytes


def head_pages(layer_shapes):
    """Return the local full-head page count and aligned FP32 GPU footprint."""
    geometry = StateGeometry(layer_shapes)
    pages, payload, allocated = 0, 0, 0
    for shape in geometry.layer_shapes.values():
        if len(shape) != 4 or shape[0] != 1:
            raise ValueError("Paged state expects local layer shape [1,H,K,V]")
        _, heads, key, value = shape
        size = key * value * FP32_ITEMSIZE
        pages += heads
        payload += heads * size
        allocated += heads * ((size + 255) // 256 * 256)
    return pages, payload, allocated
