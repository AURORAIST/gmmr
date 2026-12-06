"""Persistent coordinate tables; changed matrix groups share untouched groups."""

from dataclasses import dataclass, field
from types import MappingProxyType


@dataclass(frozen=True, eq=False, slots=True)
class Group:
    """Immutable coordinate table of one matrix, shared until it changes."""

    tiles: object = field(default_factory=lambda: MappingProxyType({}))

    def updated(self, changes):
        """Apply ``(epoch, row, column) -> (key, ref)`` edits to a copy."""
        tiles = dict(self.tiles)
        for coordinate, leaf in changes.items():
            if leaf[1] is None:
                tiles.pop(coordinate, None)
            else:
                tiles[coordinate] = leaf
        return Group(MappingProxyType(tiles)) if tiles else None


@dataclass(frozen=True, eq=False, slots=True)
class Node:
    """Snapshot root mapping a matrix id to its coordinate group."""

    children: object = field(default_factory=lambda: MappingProxyType({}))


@dataclass(frozen=True)
class PageTable:
    root: Node = field(default_factory=Node)

    def get(self, key):
        group = self.root.children.get(key.matrix_id)
        if group is None:
            return None
        leaf = group.tiles.get((key.layout_epoch, key.row, key.column))
        return None if leaf is None else leaf[1]

    def updated(self, changes):
        if not changes:
            return self
        grouped = {}
        for key, value in changes.items():
            tiles = grouped.get(key.matrix_id)
            if tiles is None:
                grouped[key.matrix_id] = tiles = {}
            tiles[(key.layout_epoch, key.row, key.column)] = (key, value)
        children = dict(self.root.children)
        for matrix_id, tiles in grouped.items():
            group = children.get(matrix_id)
            replacement = (
                Group(MappingProxyType(tiles))
                if group is None
                else group.updated(tiles)
            )
            if replacement is None:
                children.pop(matrix_id, None)
            else:
                children[matrix_id] = replacement
        return PageTable(Node(MappingProxyType(children)))

    def items(self):
        for group in self.root.children.values():
            yield from group.tiles.values()
